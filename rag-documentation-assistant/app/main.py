"""FastAPI application serving the self-corrective RAG technical documentation assistant."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any
import uuid

from fastapi import Body, FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from app.config import Settings, get_settings
from app.graph import build_rag_graph, create_llm
from app.ingestion import (
    DocumentRegistry,
    IngestionPipeline,
    create_ingestion_pipeline,
    create_vector_store,
)
from app.memory import ConversationMemory, FeedbackStore
from app.schemas import (
    CustomDocumentInput,
    DocumentDetailResponse,
    DocumentInfo,
    DocumentsListResponse,
    DocumentUpdateRequest,
    FeedbackRequest,
    FeedbackResponse,
    GradedDocumentSummary,
    IngestedDocResult,
    IngestResponse,
    IngestUrlRequest,
    QueryRequest,
    QueryResponse,
    ResetRequest,
    ResetResponse,
    SourceCitation,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_urls_input(raw_urls: list[Any]) -> list[str]:
    """Normalize form-data URL inputs (JSON array strings, comma/newline-separated, or plain strings)."""
    parsed: list[str] = []
    for item in raw_urls:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, list):
                    parsed.extend(str(u).strip() for u in loaded if str(u).strip())
                    continue
            except json.JSONDecodeError:
                pass
        for part in stripped.replace(",", "\n").splitlines():
            if part.strip():
                parsed.append(part.strip())
    return parsed


def create_app(
    settings: Settings | None = None,
    pipeline: IngestionPipeline | None = None,
    rag_graph: Any | None = None,
    feedback_store: FeedbackStore | None = None,
    memory: ConversationMemory | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with optional dependency overrides."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        vector_store = None
        if pipeline is not None:
            application.state.pipeline = pipeline
        else:
            vector_store = create_vector_store(cfg)
            application.state.pipeline = create_ingestion_pipeline(
                settings=cfg, vector_store=vector_store
            )

        registry_exists = Path(cfg.doc_registry_path).exists()
        if cfg.auto_ingest_on_startup and not registry_exists:
            corpus_path = Path(cfg.corpus_dir)
            if corpus_path.exists():
                await asyncio.to_thread(
                    application.state.pipeline.ingest_directory, corpus_path
                )

        if rag_graph is not None:
            application.state.rag_graph = rag_graph
        else:
            try:
                llm = create_llm(cfg)
                store = vector_store or application.state.pipeline.vector_store
                application.state.rag_graph = build_rag_graph(
                    llm=llm,
                    vector_store=store,
                    enable_hallucination_check=cfg.enable_hallucination_check,
                    max_hallucination_retries=cfg.max_hallucination_retries,
                )
                application.state.llm_error = None
            except Exception as exc:
                application.state.rag_graph = None
                application.state.llm_error = str(exc)

        application.state.memory = memory or ConversationMemory()
        application.state.feedback_store = feedback_store or FeedbackStore(cfg.feedback_path)
        application.state.settings = cfg
        yield

    application = FastAPI(
        title="Technical Documentation RAG Assistant",
        description=(
            "Self-corrective Retrieval-Augmented Generation API powered by LangGraph, "
            "ChromaDB, HuggingFace sentence-transformers, and Gemini."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def ui_home() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>Technical Documentation RAG Assistant</h1>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @application.get("/health")
    async def health_check(request: Request) -> dict[str, Any]:
        docs = request.app.state.pipeline.registry.list_all()
        return {
            "status": "ok",
            "llm_ready": request.app.state.rag_graph is not None,
            "llm_error": getattr(request.app.state, "llm_error", None),
            "gemini_model": request.app.state.settings.gemini_model,
            "embedding_model": request.app.state.settings.embedding_model,
            "indexed_documents": len(docs),
            "indexed_chunks": sum(d.get("chunk_count", 0) for d in docs),
        }

    @application.post("/query", response_model=QueryResponse)
    async def query_docs(payload: QueryRequest, request: Request) -> QueryResponse:
        graph = request.app.state.rag_graph
        if graph is None:
            detail = getattr(request.app.state, "llm_error", None) or "LLM workflow is not initialized."
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=detail,
            )

        mem: ConversationMemory = request.app.state.memory
        history = mem.get_history(payload.session_id)

        initial_state = {
            "question": payload.question,
            "chat_history": history,
            "top_k": payload.top_k,
            "max_retries": payload.max_retries,
            "retry_count": 0,
            "generation_attempts": 0,
            "workflow_trace": [],
        }

        try:
            final_state = await asyncio.to_thread(graph.invoke, initial_state)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"RAG workflow execution failed: {exc}",
            ) from exc

        answer = final_state.get("generation", "")
        if payload.session_id and answer:
            mem.add_turn(payload.session_id, payload.question, answer)

        sources = [SourceCitation(**src) for src in final_state.get("sources", [])]
        graded = (
            [GradedDocumentSummary(**g) for g in final_state.get("graded_results", [])]
            if payload.include_trace
            else None
        )
        trace = final_state.get("workflow_trace", []) if payload.include_trace else None

        return QueryResponse(
            query_id=str(uuid.uuid4()),
            question=payload.question,
            rewritten_query=final_state.get("rewritten_query", payload.question),
            query_type=final_state.get("query_type", "conceptual"),
            answer=answer,
            sources=sources,
            retry_count=final_state.get("retry_count", 0),
            fallback_used=final_state.get("fallback_used", False),
            is_grounded=final_state.get("is_grounded"),
            hallucination_reason=final_state.get("hallucination_reason"),
            workflow_trace=trace,
            graded_documents=graded,
        )

    @application.post("/ingest", response_model=IngestResponse)
    async def ingest_documents(request: Request) -> IngestResponse:
        """Accept JSON (`{"urls": [...], "documents": [...]}`) or multipart/form-data (`files`/`urls`)."""
        pipe: IngestionPipeline = request.app.state.pipeline
        content_type = request.headers.get("content-type", "").lower()

        urls: list[str] = []
        custom_docs: list[CustomDocumentInput] = []
        uploaded_files: list[tuple[str, bytes]] = []

        if "application/json" in content_type:
            try:
                body = await request.json()
                parsed = IngestUrlRequest.model_validate(body)
                urls = [u.strip() for u in parsed.urls if u.strip()]
                custom_docs = list(parsed.documents)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid JSON payload: {exc}",
                ) from exc
        elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            raw_url_fields = form.getlist("urls") + form.getlist("url")
            urls = _parse_urls_input(raw_url_fields)

            for field_name in ("files", "file"):
                for item in form.getlist(field_name):
                    if isinstance(item, UploadFile) and item.filename:
                        data = await item.read()
                        uploaded_files.append((item.filename, data))
        else:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Send either 'application/json' with {'urls'/'documents'} or 'multipart/form-data' with 'files'/'urls'.",
            )

        if not uploaded_files and not urls and not custom_docs:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one file upload ('files'), URL ('urls'), or custom document ('documents').",
            )

        results: list[IngestedDocResult] = []
        errors: list[dict[str, str]] = []

        for filename, raw_bytes in uploaded_files:
            try:
                res = await asyncio.to_thread(pipe.ingest_bytes, filename, raw_bytes)
                results.append(IngestedDocResult(**res))
            except Exception as exc:
                errors.append({"source": filename, "error": str(exc)})

        for url in urls:
            try:
                res = await asyncio.to_thread(pipe.ingest_url, url)
                results.append(IngestedDocResult(**res))
            except Exception as exc:
                errors.append({"source": url, "error": str(exc)})

        for doc in custom_docs:
            try:
                res = await asyncio.to_thread(pipe.ingest_text, doc.source, doc.content)
                results.append(IngestedDocResult(**res))
            except Exception as exc:
                errors.append({"source": doc.source, "error": str(exc)})

        if not results and errors:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"message": "All ingestion attempts failed.", "errors": errors},
            )

        total_chunks = sum(r.chunks_indexed for r in results)
        return IngestResponse(
            status="partial_success" if errors else "success",
            documents_ingested=len(results),
            total_chunks_added=total_chunks,
            results=results,
            errors=errors,
        )

    @application.get("/documents", response_model=DocumentsListResponse)
    async def list_documents(request: Request) -> DocumentsListResponse:
        registry: DocumentRegistry = request.app.state.pipeline.registry
        docs = [DocumentInfo(**entry) for entry in registry.list_all()]
        return DocumentsListResponse(
            total_documents=len(docs),
            total_chunks=sum(d.chunk_count for d in docs),
            documents=docs,
        )

    @application.post("/documents/reset", response_model=ResetResponse)
    async def reset_documents(
        request: Request,
        reingest_default: bool = False,
        payload: ResetRequest | None = Body(default=None),
    ) -> ResetResponse:
        pipe: IngestionPipeline = request.app.state.pipeline
        should_reingest = payload.reingest_default if payload is not None else reingest_default
        outcome = await asyncio.to_thread(
            pipe.reset,
            request.app.state.settings.corpus_dir,
            should_reingest,
        )
        return ResetResponse(
            status="reset_and_reingested" if should_reingest else "cleared",
            cleared_documents=outcome["cleared_documents"],
            cleared_chunks=outcome["cleared_chunks"],
            reingested_documents=outcome["reingested_documents"],
            reingested_chunks=outcome["reingested_chunks"],
            results=[IngestedDocResult(**item) for item in outcome["results"]],
        )

    @application.get("/documents/{doc_id}", response_model=DocumentDetailResponse)
    async def get_document(doc_id: str, request: Request) -> DocumentDetailResponse:
        pipe: IngestionPipeline = request.app.state.pipeline
        doc = await asyncio.to_thread(pipe.get_document, doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return DocumentDetailResponse(**doc)

    @application.put("/documents/{doc_id}", response_model=IngestedDocResult)
    async def update_document(
        doc_id: str,
        payload: DocumentUpdateRequest,
        request: Request,
    ) -> IngestedDocResult:
        pipe: IngestionPipeline = request.app.state.pipeline
        try:
            updated = await asyncio.to_thread(
                pipe.update_document,
                doc_id,
                payload.content,
                payload.source,
                payload.source_type,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return IngestedDocResult(**updated)

    @application.delete("/documents/{doc_id}")
    async def delete_document(doc_id: str, request: Request) -> dict[str, str]:
        pipe: IngestionPipeline = request.app.state.pipeline
        deleted = await asyncio.to_thread(pipe.delete_document, doc_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return {"status": "deleted", "doc_id": doc_id}

    @application.post(
        "/feedback",
        response_model=FeedbackResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def submit_feedback(
        payload: FeedbackRequest, request: Request
    ) -> FeedbackResponse:
        store: FeedbackStore = request.app.state.feedback_store
        saved = await asyncio.to_thread(
            store.save_feedback, payload.model_dump(exclude_none=True)
        )
        return FeedbackResponse(status="recorded", feedback=saved)

    return application


app = create_app()
