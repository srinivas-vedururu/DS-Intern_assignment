"""Document ingestion pipeline: loading, structure-aware chunking, embedding, and indexing."""

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import httpx
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader

from app.config import Settings, get_settings

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}


def build_doc_id(source: str) -> str:
    """Compute a deterministic document ID from the normalized source identifier."""
    normalized = source.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def extract_html_text(html_content: str) -> tuple[str, str]:
    """Extract clean readable text and optional page title from HTML."""
    soup = BeautifulSoup(html_content, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned, title


def extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Extract non-empty text per page from PDF bytes."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((idx, text))
    return pages


class DocumentRegistry:
    """Thread-safe JSON registry tracking indexed corpus documents and metadata."""

    def __init__(self, registry_path: str | Path) -> None:
        self._path = Path(registry_path)
        self._lock = Lock()

    def _read_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        raw = self._path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        return json.loads(raw)

    def _write_unlocked(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def upsert(self, entry: dict[str, Any]) -> None:
        """Insert or update a document metadata entry."""
        with self._lock:
            data = self._read_unlocked()
            data[entry["doc_id"]] = entry
            self._write_unlocked(data)

    def delete(self, doc_id: str) -> bool:
        """Delete a document metadata entry by doc_id."""
        with self._lock:
            data = self._read_unlocked()
            if doc_id not in data:
                return False
            del data[doc_id]
            self._write_unlocked(data)
            return True

    def get(self, doc_id: str) -> dict[str, Any] | None:
        """Return metadata entry for a single doc_id if present."""
        with self._lock:
            data = self._read_unlocked()
        return data.get(doc_id)

    def clear(self) -> list[dict[str, Any]]:
        """Clear all entries from the registry and return the previous entries."""
        with self._lock:
            data = self._read_unlocked()
            entries = list(data.values())
            self._write_unlocked({})
        return entries

    def list_all(self) -> list[dict[str, Any]]:
        """Return all registered document metadata entries sorted by source."""
        with self._lock:
            data = self._read_unlocked()
        return sorted(data.values(), key=lambda item: item.get("source", ""))


class IngestionPipeline:
    """Handles loading, splitting, embedding, and indexing technical documents."""

    def __init__(
        self,
        vector_store: Any,
        registry: DocumentRegistry,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        content_dir: str | Path | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.registry = registry
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.content_dir = (
            Path(content_dir)
            if content_dir is not None
            else self.registry._path.parent / "doc_contents"
        )

        self._md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_markdown(self, text: str, source: str, doc_id: str) -> list[Document]:
        """Split Markdown using header hierarchy followed by recursive character chunks."""
        header_docs = self._md_splitter.split_text(text)
        if not header_docs:
            header_docs = [Document(page_content=text, metadata={})]

        chunks = self._text_splitter.split_documents(header_docs)
        result: list[Document] = []
        for idx, chunk in enumerate(chunks):
            headers = [
                chunk.metadata.get(k, "").strip()
                for k in ("h1", "h2", "h3")
                if chunk.metadata.get(k)
            ]
            section = " > ".join(headers) if headers else "Introduction"
            result.append(
                Document(
                    page_content=chunk.page_content,
                    metadata={
                        "doc_id": doc_id,
                        "source": source,
                        "section": section,
                        "chunk_index": idx,
                    },
                )
            )
        return result

    def split_plain_segments(
        self,
        segments: list[tuple[str, str]],
        source: str,
        doc_id: str,
    ) -> list[Document]:
        """Split plain text segments (section_label, text) into indexed chunks."""
        base_docs = [
            Document(page_content=seg_text, metadata={"section": seg_label})
            for seg_label, seg_text in segments
            if seg_text.strip()
        ]
        chunks = self._text_splitter.split_documents(base_docs)
        result: list[Document] = []
        for idx, chunk in enumerate(chunks):
            result.append(
                Document(
                    page_content=chunk.page_content,
                    metadata={
                        "doc_id": doc_id,
                        "source": source,
                        "section": chunk.metadata.get("section", "Body"),
                        "chunk_index": idx,
                    },
                )
            )
        return result

    def _content_file(self, doc_id: str) -> Path:
        return self.content_dir / f"{doc_id}.txt"

    def _save_content(self, doc_id: str, text: str) -> None:
        self.content_dir.mkdir(parents=True, exist_ok=True)
        self._content_file(doc_id).write_text(text, encoding="utf-8")

    def _delete_content(self, doc_id: str) -> None:
        path = self._content_file(doc_id)
        if path.exists():
            path.unlink()

    def _index_chunks(
        self,
        doc_id: str,
        source: str,
        source_type: str,
        chunks: list[Document],
        char_count: int,
        raw_text: str = "",
    ) -> dict[str, Any]:
        """Replace existing chunks for doc_id and insert new chunks into the vector store."""
        if not chunks:
            raise ValueError(f"No indexable text content extracted from '{source}'.")

        # Remove prior chunks for the same source to make ingestion idempotent
        try:
            self.vector_store.delete(where={"doc_id": doc_id})
        except Exception:
            pass

        chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        self.vector_store.add_documents(documents=chunks, ids=chunk_ids)

        if raw_text:
            self._save_content(doc_id, raw_text)

        ingested_at = datetime.now(timezone.utc).isoformat()
        entry = {
            "doc_id": doc_id,
            "source": source,
            "source_type": source_type,
            "chunk_count": len(chunks),
            "char_count": char_count,
            "ingested_at": ingested_at,
        }
        self.registry.upsert(entry)
        return {
            "doc_id": doc_id,
            "source": source,
            "source_type": source_type,
            "chunks_indexed": len(chunks),
            "ingested_at": ingested_at,
        }

    def ingest_bytes(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        """Ingest an uploaded or local file from raw bytes."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}' for '{filename}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        doc_id = build_doc_id(filename)

        if ext in {".md", ".markdown"}:
            text = raw_bytes.decode("utf-8", errors="replace")
            chunks = self.split_markdown(text, source=filename, doc_id=doc_id)
            return self._index_chunks(doc_id, filename, "markdown", chunks, len(text), raw_text=text)

        if ext == ".txt":
            text = raw_bytes.decode("utf-8", errors="replace")
            chunks = self.split_plain_segments([("Body", text)], source=filename, doc_id=doc_id)
            return self._index_chunks(doc_id, filename, "text", chunks, len(text), raw_text=text)

        if ext in {".html", ".htm"}:
            html_str = raw_bytes.decode("utf-8", errors="replace")
            text, title = extract_html_text(html_str)
            label = title or "HTML Body"
            chunks = self.split_plain_segments([(label, text)], source=filename, doc_id=doc_id)
            return self._index_chunks(doc_id, filename, "html", chunks, len(text), raw_text=text)

        # PDF
        pages = extract_pdf_pages(raw_bytes)
        segments = [(f"Page {page_num}", page_text) for page_num, page_text in pages]
        full_text = "\n\n".join(page_text for _, page_text in pages)
        chunks = self.split_plain_segments(segments, source=filename, doc_id=doc_id)
        return self._index_chunks(doc_id, filename, "pdf", chunks, len(full_text), raw_text=full_text)

    def ingest_file(self, file_path: str | Path) -> dict[str, Any]:
        """Load and ingest a single local file from disk."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return self.ingest_bytes(path.name, path.read_bytes())

    def ingest_text(
        self,
        source: str,
        content: str,
        source_type: str | None = None,
    ) -> dict[str, Any]:
        """Create or overwrite a document directly from text or Markdown content."""
        cleaned_source = source.strip()
        if not cleaned_source:
            raise ValueError("Document source name cannot be blank.")
        if not content.strip():
            raise ValueError(f"Document content for '{cleaned_source}' cannot be blank.")

        doc_id = build_doc_id(cleaned_source)
        inferred_type = source_type or (
            "markdown"
            if cleaned_source.lower().endswith((".md", ".markdown"))
            else "text"
        )
        if inferred_type in {"markdown", "url_markdown"}:
            chunks = self.split_markdown(content, source=cleaned_source, doc_id=doc_id)
        else:
            chunks = self.split_plain_segments([("Body", content)], source=cleaned_source, doc_id=doc_id)
        return self._index_chunks(
            doc_id,
            cleaned_source,
            inferred_type,
            chunks,
            len(content),
            raw_text=content,
        )

    def ingest_url(self, url: str, timeout: float = 20.0) -> dict[str, Any]:
        """Fetch and ingest a web page or raw markdown/text document from a URL."""
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid HTTP/HTTPS URL: '{url}'")

        response = httpx.get(url.strip(), timeout=timeout, follow_redirects=True)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "").lower()
        doc_id = build_doc_id(url)

        if url.lower().endswith((".md", ".markdown")) or "text/markdown" in content_type:
            text = response.text
            chunks = self.split_markdown(text, source=url, doc_id=doc_id)
            return self._index_chunks(doc_id, url, "url_markdown", chunks, len(text), raw_text=text)

        if "text/plain" in content_type:
            text = response.text
            chunks = self.split_plain_segments([("Body", text)], source=url, doc_id=doc_id)
            return self._index_chunks(doc_id, url, "url_text", chunks, len(text), raw_text=text)

        if "application/pdf" in content_type or url.lower().endswith(".pdf"):
            pages = extract_pdf_pages(response.content)
            segments = [(f"Page {p}", t) for p, t in pages]
            full_text = "\n\n".join(t for _, t in pages)
            chunks = self.split_plain_segments(segments, source=url, doc_id=doc_id)
            return self._index_chunks(doc_id, url, "url_pdf", chunks, len(full_text), raw_text=full_text)

        text, title = extract_html_text(response.text)
        label = title or "Web Page"
        chunks = self.split_plain_segments([(label, text)], source=url, doc_id=doc_id)
        return self._index_chunks(doc_id, url, "url_html", chunks, len(text), raw_text=text)

    def ingest_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        """Ingest all supported documentation files inside a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            return []
        results: list[dict[str, Any]] = []
        for path in sorted(dir_path.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.ingest_file(path))
        return results

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Retrieve a document's metadata and full editable text by doc_id."""
        entry = self.registry.get(doc_id)
        if entry is None:
            return None

        content_file = self._content_file(doc_id)
        if content_file.exists():
            content = content_file.read_text(encoding="utf-8")
        else:
            content = self._reconstruct_from_vector_store(doc_id)
        return {**entry, "content": content}

    def _reconstruct_from_vector_store(self, doc_id: str) -> str:
        """Fallback content reconstruction from indexed chunks when raw file is absent."""
        if hasattr(self.vector_store, "get"):
            try:
                data = self.vector_store.get(
                    where={"doc_id": doc_id},
                    include=["documents", "metadatas"],
                )
                docs = data.get("documents") or []
                metas = data.get("metadatas") or [{} for _ in docs]
                paired = sorted(
                    zip(docs, metas),
                    key=lambda pair: int((pair[1] or {}).get("chunk_index", 0)),
                )
                return "\n\n".join(text for text, _ in paired if text)
            except Exception:
                pass
        return ""

    def update_document(
        self,
        doc_id: str,
        content: str,
        source: str | None = None,
        source_type: str | None = None,
    ) -> dict[str, Any] | None:
        """Update an existing document's content/name and re-index its chunks."""
        existing = self.registry.get(doc_id)
        if existing is None:
            return None
        if not content.strip():
            raise ValueError("Document content cannot be blank.")

        target_source = source.strip() if source and source.strip() else existing["source"]
        target_type = source_type or existing.get("source_type", "text")
        if target_source.lower().endswith((".md", ".markdown")) and source_type is None:
            target_type = "markdown"

        if target_type in {"markdown", "url_markdown"}:
            chunks = self.split_markdown(content, source=target_source, doc_id=doc_id)
        else:
            chunks = self.split_plain_segments(
                [("Body", content)], source=target_source, doc_id=doc_id
            )

        return self._index_chunks(
            doc_id,
            target_source,
            target_type,
            chunks,
            len(content),
            raw_text=content,
        )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the vector store, content store, and metadata registry."""
        existed = self.registry.delete(doc_id)
        self._delete_content(doc_id)
        if existed:
            try:
                self.vector_store.delete(where={"doc_id": doc_id})
            except Exception:
                pass
        return existed

    def reset(
        self,
        corpus_dir: str | Path | None = None,
        reingest_default: bool = False,
    ) -> dict[str, Any]:
        """Clear all indexed documents and optionally re-ingest the default corpus."""
        previous_entries = self.registry.clear()
        cleared_docs = len(previous_entries)
        cleared_chunks = sum(int(item.get("chunk_count", 0)) for item in previous_entries)

        for entry in previous_entries:
            doc_id = entry.get("doc_id")
            if doc_id:
                self._delete_content(doc_id)
                try:
                    self.vector_store.delete(where={"doc_id": doc_id})
                except Exception:
                    pass

        # Ensure any orphaned vectors in ChromaDB are also removed
        if hasattr(self.vector_store, "get"):
            try:
                all_data = self.vector_store.get(include=[])
                all_ids = all_data.get("ids") or []
                if all_ids:
                    cleared_chunks = max(cleared_chunks, len(all_ids))
                    self.vector_store.delete(ids=all_ids)
            except Exception:
                pass

        if self.content_dir.exists():
            for file_path in self.content_dir.glob("*.txt"):
                file_path.unlink(missing_ok=True)

        results: list[dict[str, Any]] = []
        if reingest_default and corpus_dir is not None:
            results = self.ingest_directory(corpus_dir)

        return {
            "cleared_documents": cleared_docs,
            "cleared_chunks": cleared_chunks,
            "reingested_documents": len(results),
            "reingested_chunks": sum(item["chunks_indexed"] for item in results),
            "results": results,
        }


def create_vector_store(settings: Settings | None = None) -> Chroma:
    """Create a persistent ChromaDB vector store with HuggingFace sentence-transformers."""
    cfg = settings or get_settings()
    Path(cfg.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=cfg.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=cfg.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=cfg.chroma_persist_dir,
    )


def create_ingestion_pipeline(
    settings: Settings | None = None,
    vector_store: Chroma | None = None,
) -> IngestionPipeline:
    """Factory that builds an IngestionPipeline wired to Settings."""
    cfg = settings or get_settings()
    store = vector_store or create_vector_store(cfg)
    registry = DocumentRegistry(cfg.doc_registry_path)
    return IngestionPipeline(
        vector_store=store,
        registry=registry,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
