"""Integration tests for the FastAPI endpoints using TestClient."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.ingestion import DocumentRegistry, IngestionPipeline
from app.main import create_app
from app.memory import ConversationMemory, FeedbackStore
from tests.test_ingestion import InMemoryVectorStore


class StubRAGGraph:
    """Stub graph capturing inputs including chat_history for API endpoint tests."""

    def __init__(self) -> None:
        self.invocations: list[dict] = []

    def invoke(self, state: dict) -> dict:
        self.invocations.append(state)
        return {
            "question": state["question"],
            "rewritten_query": f"expanded: {state['question']}",
            "query_type": "how-to",
            "generation": "Use `Depends()` for dependency injection [1].",
            "sources": [
                {
                    "citation_id": 1,
                    "source": "fastapi_guide.md",
                    "section": "Dependency Injection",
                    "doc_id": "doc123",
                    "chunk_index": 0,
                    "score": 0.12,
                    "excerpt": "FastAPI includes a hierarchical dependency injection system...",
                }
            ],
            "retry_count": 0,
            "fallback_used": False,
            "is_grounded": True,
            "hallucination_reason": "All claims supported.",
            "workflow_trace": ["analyze_query", "retrieve", "grade_documents(1/1)", "generate"],
            "graded_results": [
                {
                    "source": "fastapi_guide.md",
                    "section": "Dependency Injection",
                    "grade": "relevant",
                    "reason": "Explains Depends().",
                }
            ],
        }


def _build_test_client(tmp_path: Path) -> tuple[TestClient, StubRAGGraph, FeedbackStore]:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    pipeline = IngestionPipeline(vector_store=store, registry=registry)
    stub_graph = StubRAGGraph()
    feedback_store = FeedbackStore(tmp_path / "feedback.jsonl")
    memory = ConversationMemory()
    settings = Settings(
        google_api_key="test-key",
        auto_ingest_on_startup=False,
        corpus_dir=str(tmp_path / "corpus"),
        doc_registry_path=str(tmp_path / "registry.json"),
        feedback_path=str(tmp_path / "feedback.jsonl"),
    )
    app = create_app(
        settings=settings,
        pipeline=pipeline,
        rag_graph=stub_graph,
        feedback_store=feedback_store,
        memory=memory,
    )
    return TestClient(app), stub_graph, feedback_store


def test_health_and_ui_endpoints(tmp_path: Path) -> None:
    client, _, _ = _build_test_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["llm_ready"] is True

        home = client.get("/")
        assert home.status_code == 200
        assert "Technical Documentation RAG Assistant" in home.text


def test_ingest_files_and_urls_and_list_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, _ = _build_test_client(tmp_path)

    mock_response = MagicMock()
    mock_response.headers = {"content-type": "text/markdown"}
    mock_response.text = "# Remote Doc\n\nFetched from URL."
    mock_response.raise_for_status = MagicMock()
    monkeypatch.setattr("app.ingestion.httpx.get", lambda *args, **kwargs: mock_response)

    with client:
        # Multipart file upload
        upload_res = client.post(
            "/ingest",
            files=[("files", ("guide.md", b"# Guide\n\nFastAPI content.", "text/markdown"))],
        )
        assert upload_res.status_code == 200
        assert upload_res.json()["documents_ingested"] == 1
        doc_id = upload_res.json()["results"][0]["doc_id"]

        # JSON URL ingestion
        url_res = client.post("/ingest", json={"urls": ["https://example.com/doc.md"]})
        assert url_res.status_code == 200
        assert url_res.json()["documents_ingested"] == 1

        # List documents
        docs_res = client.get("/documents")
        assert docs_res.status_code == 200
        assert docs_res.json()["total_documents"] == 2

        # Delete one document
        del_res = client.delete(f"/documents/{doc_id}")
        assert del_res.status_code == 200
        assert client.get("/documents").json()["total_documents"] == 1

        # Deleting missing doc returns 404
        assert client.delete("/documents/nonexistent").status_code == 404


def test_ingest_validation_errors(tmp_path: Path) -> None:
    client, _, _ = _build_test_client(tmp_path)
    with client:
        empty_form = client.post("/ingest", data={"urls": ""})
        assert empty_form.status_code == 400

        bad_ext = client.post(
            "/ingest",
            files=[("files", ("malware.exe", b"mz", "application/octet-stream"))],
        )
        assert bad_ext.status_code == 400


def test_query_with_session_memory_and_feedback(tmp_path: Path) -> None:
    client, stub_graph, feedback_store = _build_test_client(tmp_path)
    with client:
        # Blank question triggers 422 validation error
        bad_q = client.post("/query", json={"question": "   "})
        assert bad_q.status_code == 422

        # First turn in session
        r1 = client.post(
            "/query",
            json={"question": "How does FastAPI Depends work?", "session_id": "sess-1"},
        )
        assert r1.status_code == 200
        data1 = r1.json()
        assert data1["query_type"] == "how-to"
        assert len(data1["sources"]) == 1
        assert stub_graph.invocations[0]["chat_history"] == []

        # Second turn receives prior conversation turn in chat_history
        r2 = client.post(
            "/query",
            json={"question": "What about yield cleanup?", "session_id": "sess-1"},
        )
        assert r2.status_code == 200
        assert len(stub_graph.invocations[1]["chat_history"]) == 2

        # Submit feedback
        fb = client.post(
            "/feedback",
            json={
                "rating": "up",
                "query_id": data1["query_id"],
                "question": data1["question"],
                "comment": "Clear citation!",
            },
        )
        assert fb.status_code == 201
        assert len(feedback_store.list_feedback()) == 1


def test_create_read_update_and_reset_documents(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "seed.md").write_text("# Seed\n\nSeed documentation.", encoding="utf-8")

    pipeline = IngestionPipeline(vector_store=store, registry=registry)
    settings = Settings(
        google_api_key="test-key",
        auto_ingest_on_startup=False,
        corpus_dir=str(corpus_dir),
        doc_registry_path=str(tmp_path / "registry.json"),
        feedback_path=str(tmp_path / "feedback.jsonl"),
    )
    app = create_app(
        settings=settings,
        pipeline=pipeline,
        rag_graph=StubRAGGraph(),
        feedback_store=FeedbackStore(tmp_path / "feedback.jsonl"),
        memory=ConversationMemory(),
    )

    with TestClient(app) as client:
        # Create custom document via JSON POST /ingest
        create_res = client.post(
            "/ingest",
            json={"documents": [{"source": "notes.md", "content": "# Notes\n\nOriginal text."}]},
        )
        assert create_res.status_code == 200
        doc_id = create_res.json()["results"][0]["doc_id"]

        # Read full content via GET /documents/{doc_id}
        detail = client.get(f"/documents/{doc_id}")
        assert detail.status_code == 200
        assert detail.json()["content"] == "# Notes\n\nOriginal text."

        # Modify document via PUT /documents/{doc_id}
        upd = client.put(
            f"/documents/{doc_id}",
            json={"source": "updated_notes.md", "content": "# Notes\n\nEdited content."},
        )
        assert upd.status_code == 200
        assert upd.json()["source"] == "updated_notes.md"
        assert client.get(f"/documents/{doc_id}").json()["content"] == "# Notes\n\nEdited content."

        # Missing doc returns 404
        assert client.get("/documents/missing").status_code == 404
        assert client.put("/documents/missing", json={"content": "abc"}).status_code == 404

        # Reset and restore default corpus
        rst_default = client.post("/documents/reset", json={"reingest_default": True})
        assert rst_default.status_code == 200
        assert rst_default.json()["cleared_documents"] == 1
        assert rst_default.json()["reingested_documents"] == 1
        assert client.get("/documents").json()["documents"][0]["source"] == "seed.md"

        # Reset and clear completely
        rst_clear = client.post("/documents/reset", json={"reingest_default": False})
        assert rst_clear.status_code == 200
        assert rst_clear.json()["cleared_documents"] == 1
        assert rst_clear.json()["reingested_documents"] == 0
        assert client.get("/documents").json()["total_documents"] == 0

