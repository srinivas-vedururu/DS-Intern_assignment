"""Unit tests for the self-corrective LangGraph workflow and routing logic."""

from typing import Any
from langchain_core.documents import Document

from app.graph import _extract_text, build_rag_graph
from app.state import (
    DocumentGradeOutput,
    HallucinationCheckOutput,
    QueryAnalysisOutput,
    QueryRewriteOutput,
)


class FakeRunnable:
    """Simple runnable returning queued or callback-computed results."""

    def __init__(self, handler) -> None:
        self._handler = handler

    def invoke(self, messages: Any) -> Any:
        return self._handler(messages)

    def batch(self, batches: list[Any], config: dict[str, Any] | None = None) -> list[Any]:
        return [self._handler(m) for m in batches]


class FakeLLM:
    """Programmable fake chat model supporting with_structured_output and invoke."""

    def __init__(
        self,
        grade_fn,
        rewrite_queries: list[str] | None = None,
        hallucination_sequence: list[str] | None = None,
        answer_text: str = "FastAPI uses UploadFile for multipart uploads [1].",
    ) -> None:
        self.grade_fn = grade_fn
        self.rewrite_queries = list(rewrite_queries or ["expanded fallback query"])
        self.hallucination_sequence = list(hallucination_sequence or ["yes"])
        self.answer_text = answer_text
        self.generate_calls = 0

    def with_structured_output(self, schema: type[Any]) -> FakeRunnable:
        if schema is QueryAnalysisOutput:
            return FakeRunnable(
                lambda _: QueryAnalysisOutput(
                    rewritten_query="initial search query",
                    query_type="how-to",
                )
            )
        if schema is DocumentGradeOutput:
            return FakeRunnable(self.grade_fn)
        if schema is QueryRewriteOutput:
            def _next_rewrite(_: Any) -> QueryRewriteOutput:
                q = self.rewrite_queries.pop(0) if self.rewrite_queries else "retry query"
                return QueryRewriteOutput(rewritten_query=q)
            return FakeRunnable(_next_rewrite)
        if schema is HallucinationCheckOutput:
            def _next_hallucination(_: Any) -> HallucinationCheckOutput:
                verdict = self.hallucination_sequence.pop(0) if self.hallucination_sequence else "yes"
                return HallucinationCheckOutput(
                    is_grounded=verdict,
                    reason="Grounded check result.",
                )
            return FakeRunnable(_next_hallucination)
        raise ValueError(f"Unsupported schema: {schema}")

    def invoke(self, messages: Any) -> Any:
        self.generate_calls += 1
        text = self.answer_text

        class Resp:
            content = text

        return Resp()


class FakeVectorStore:
    """Fake vector store returning configured chunks per query."""

    def __init__(self, query_map: dict[str, list[tuple[Document, float]]]) -> None:
        self.query_map = query_map
        self.queries_seen: list[str] = []

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        self.queries_seen.append(query)
        return self.query_map.get(query, [])[:k]


def _make_doc(text: str, source: str = "fastapi_guide.md", section: str = "Uploads") -> Document:
    return Document(
        page_content=text,
        metadata={"source": source, "section": section, "doc_id": "abc123", "chunk_index": 0},
    )


def test_happy_path_filters_irrelevant_chunks_and_cites_relevant() -> None:
    rel_doc = _make_doc("Use UploadFile and File(...) for multipart uploads in FastAPI.")
    irr_doc = _make_doc("ChromaDB uses SQLite for persistence.", source="chromadb.md")
    store = FakeVectorStore({"initial search query": [(rel_doc, 0.2), (irr_doc, 0.7)]})

    def grade_fn(messages: Any) -> DocumentGradeOutput:
        body = messages[1].content
        if "UploadFile" in body:
            return DocumentGradeOutput(binary_score="relevant", reason="Directly explains uploads.")
        return DocumentGradeOutput(binary_score="irrelevant", reason="Unrelated ChromaDB detail.")

    llm = FakeLLM(grade_fn=grade_fn)
    graph = build_rag_graph(llm=llm, vector_store=store)
    result = graph.invoke(
        {"question": "How do file uploads work in FastAPI?", "top_k": 4, "max_retries": 2, "workflow_trace": []}
    )

    assert result["fallback_used"] is False
    assert result["retry_count"] == 0
    assert result["is_grounded"] is True
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "fastapi_guide.md"
    assert result["workflow_trace"] == [
        "analyze_query",
        "retrieve",
        "grade_documents(1/2)",
        "generate",
        "check_hallucination(grounded=True)",
    ]


def test_self_corrective_rewrite_loop_succeeds_on_retry() -> None:
    bad_doc = _make_doc("Unrelated text about Pydantic.")
    good_doc = _make_doc("Use max_retries in StateGraph conditional edges.")
    store = FakeVectorStore(
        {
            "initial search query": [(bad_doc, 0.5)],
            "langgraph conditional edges retry": [(good_doc, 0.15)],
        }
    )

    def grade_fn(messages: Any) -> DocumentGradeOutput:
        if "max_retries" in messages[1].content:
            return DocumentGradeOutput(binary_score="relevant", reason="Answers loop prevention.")
        return DocumentGradeOutput(binary_score="irrelevant", reason="Off topic.")

    llm = FakeLLM(
        grade_fn=grade_fn,
        rewrite_queries=["langgraph conditional edges retry"],
        answer_text="Track retry_count and check max_retries in conditional edges [1].",
    )
    graph = build_rag_graph(llm=llm, vector_store=store)
    result = graph.invoke(
        {"question": "How to stop infinite loops?", "top_k": 4, "max_retries": 2, "workflow_trace": []}
    )

    assert result["retry_count"] == 1
    assert result["fallback_used"] is False
    assert result["rewritten_query"] == "langgraph conditional edges retry"
    assert result["workflow_trace"] == [
        "analyze_query",
        "retrieve",
        "grade_documents(0/1)",
        "rewrite_query(retry=1)",
        "retrieve(retry=1)",
        "grade_documents(1/1)",
        "generate",
        "check_hallucination(grounded=True)",
    ]


def test_exhausted_retries_routes_to_fallback() -> None:
    bad_doc = _make_doc("Completely unrelated content.")
    store = FakeVectorStore(
        {
            "initial search query": [(bad_doc, 0.8)],
            "retry_1": [(bad_doc, 0.85)],
            "retry_2": [(bad_doc, 0.9)],
        }
    )
    llm = FakeLLM(
        grade_fn=lambda _: DocumentGradeOutput(binary_score="irrelevant", reason="Not relevant."),
        rewrite_queries=["retry_1", "retry_2"],
    )
    graph = build_rag_graph(llm=llm, vector_store=store)
    result = graph.invoke(
        {"question": "What is quantum teleportation?", "top_k": 4, "max_retries": 2, "workflow_trace": []}
    )

    assert result["fallback_used"] is True
    assert result["retry_count"] == 2
    assert result["sources"] == []
    assert "couldn't find enough relevant information" in result["generation"]
    assert result["workflow_trace"][-1] == "fallback_response"


def test_hallucination_check_triggers_regeneration() -> None:
    rel_doc = _make_doc("Pydantic v2 uses model_dump() instead of dict().")
    store = FakeVectorStore({"initial search query": [(rel_doc, 0.1)]})
    llm = FakeLLM(
        grade_fn=lambda _: DocumentGradeOutput(binary_score="relevant", reason="Matches question."),
        hallucination_sequence=["no", "yes"],
    )
    graph = build_rag_graph(
        llm=llm,
        vector_store=store,
        enable_hallucination_check=True,
        max_hallucination_retries=1,
    )
    result = graph.invoke(
        {"question": "How do I serialize in Pydantic v2?", "top_k": 4, "max_retries": 2, "workflow_trace": []}
    )

    assert llm.generate_calls == 2
    assert result["is_grounded"] is True
    assert result["workflow_trace"].count("generate") == 2


def test_extract_text_handles_multimodal_block_lists() -> None:
    class BlockResponse:
        content = [
            {"type": "text", "text": "Part one. ", "extras": {"signature": "abc"}},
            {"type": "text", "text": "Part two."},
        ]

    assert _extract_text(BlockResponse()) == "Part one. Part two."

