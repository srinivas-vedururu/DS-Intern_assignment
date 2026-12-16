"""Unit tests for the document ingestion and chunking pipeline."""

from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document
import pytest

from app.ingestion import DocumentRegistry, IngestionPipeline, build_doc_id


class InMemoryVectorStore:
    """Minimal in-memory fake vector store implementing add_documents/delete/similarity_search."""

    def __init__(self) -> None:
        self.items: dict[str, Document] = {}

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        for doc_id, doc in zip(ids, documents):
            self.items[doc_id] = doc

    def delete(self, where: dict[str, str] | None = None) -> None:
        if not where:
            return
        target_doc_id = where.get("doc_id")
        if target_doc_id:
            keys_to_remove = [
                k for k, doc in self.items.items() if doc.metadata.get("doc_id") == target_doc_id
            ]
            for k in keys_to_remove:
                del self.items[k]

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        docs = list(self.items.values())[:k]
        return [(d, 0.1) for d in docs]


def test_markdown_ingestion_preserves_sections_and_deduplicates(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    pipeline = IngestionPipeline(
        vector_store=store,
        registry=registry,
        chunk_size=300,
        chunk_overlap=50,
    )

    md_content = (
        "# FastAPI Guide\n\nIntro paragraph.\n\n"
        "## Dependency Injection\n\nUse Depends() to share resources cleanly across routes.\n"
    )
    res1 = pipeline.ingest_bytes("fastapi.md", md_content.encode("utf-8"))
    assert res1["source"] == "fastapi.md"
    assert res1["chunks_indexed"] >= 2
    sections = {doc.metadata["section"] for doc in store.items.values()}
    assert any("Dependency Injection" in sec for sec in sections)

    # Re-ingesting with shorter content should replace old chunks instead of duplicating
    res2 = pipeline.ingest_bytes("fastapi.md", b"# FastAPI Guide\n\nShort update.\n")
    assert res2["chunks_indexed"] == 1
    assert len(store.items) == 1
    assert len(registry.list_all()) == 1


def test_html_and_txt_ingestion(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    pipeline = IngestionPipeline(vector_store=store, registry=registry)

    html = "<html><head><title>API Docs</title><script>bad()</script></head><body><h1>Endpoint</h1><p>Use POST /query.</p></body></html>"
    res = pipeline.ingest_bytes("api.html", html.encode("utf-8"))
    assert res["source_type"] == "html"
    stored_text = " ".join(d.page_content for d in store.items.values())
    assert "Use POST /query." in stored_text
    assert "bad()" not in stored_text

    txt_res = pipeline.ingest_bytes("notes.txt", b"Plain text documentation content.")
    assert txt_res["source_type"] == "text"
    assert len(registry.list_all()) == 2


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    pipeline = IngestionPipeline(vector_store=store, registry=registry)

    with pytest.raises(ValueError, match="Unsupported file type"):
        pipeline.ingest_bytes("archive.zip", b"binary")


def test_ingest_url_html_and_invalid_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    pipeline = IngestionPipeline(vector_store=store, registry=registry)

    mock_response = MagicMock()
    mock_response.headers = {"content-type": "text/html; charset=utf-8"}
    mock_response.text = "<html><head><title>LangGraph</title></head><body><p>StateGraph docs</p></body></html>"
    mock_response.raise_for_status = MagicMock()
    monkeypatch.setattr("app.ingestion.httpx.get", lambda *args, **kwargs: mock_response)

    res = pipeline.ingest_url("https://example.com/langgraph")
    assert res["source_type"] == "url_html"
    assert res["doc_id"] == build_doc_id("https://example.com/langgraph")

    with pytest.raises(ValueError, match="Invalid HTTP/HTTPS URL"):
        pipeline.ingest_url("ftp://example.com/file.md")


def test_ingest_text_update_and_reset(tmp_path: Path) -> None:
    store = InMemoryVectorStore()
    registry = DocumentRegistry(tmp_path / "registry.json")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "default_doc.md").write_text("# Default\n\nDefault corpus text.", encoding="utf-8")

    pipeline = IngestionPipeline(vector_store=store, registry=registry)
    created = pipeline.ingest_text("custom_notes.md", "# Notes\n\nInitial version.")
    doc_id = created["doc_id"]

    fetched = pipeline.get_document(doc_id)
    assert fetched is not None
    assert fetched["content"] == "# Notes\n\nInitial version."

    updated = pipeline.update_document(
        doc_id,
        content="# Notes\n\nUpdated body.\n\n## Second Section\n\nMore details.",
        source="renamed_notes.md",
    )
    assert updated is not None
    assert updated["source"] == "renamed_notes.md"
    assert pipeline.get_document(doc_id)["content"].startswith("# Notes\n\nUpdated body.")

    # Reset and wipe everything
    cleared = pipeline.reset(corpus_dir=corpus_dir, reingest_default=False)
    assert cleared["cleared_documents"] == 1
    assert cleared["reingested_documents"] == 0
    assert len(registry.list_all()) == 0
    assert len(store.items) == 0

    # Reset and restore default corpus
    restored = pipeline.reset(corpus_dir=corpus_dir, reingest_default=True)
    assert restored["reingested_documents"] == 1
    assert len(registry.list_all()) == 1
    assert registry.list_all()[0]["source"] == "default_doc.md"

