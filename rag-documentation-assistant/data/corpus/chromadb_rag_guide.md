# ChromaDB & RAG Chunking Best Practices

ChromaDB is an open-source, lightweight embedding vector database designed for local persistence and rapid RAG prototyping.

## Persistent Client and Collections

When running a local FastAPI service, use `PersistentClient` (or `langchain_chroma.Chroma` with `persist_directory`) so indexed embeddings survive server restarts.

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma(
    collection_name="tech_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
```

### Similarity Search and Distance Scores
- `vector_store.similarity_search(query, k=4)` returns the top-k `Document` objects.
- `vector_store.similarity_search_with_score(query, k=4)` returns `(Document, distance)` tuples. In ChromaDB with default L2 distance, **lower scores indicate higher similarity**.
- You can filter searches using metadata dictionaries, e.g., `filter={"source": "fastapi_guide.md"}`.

## Chunking Strategy for Technical Documentation

Technical documentation differs from prose because it mixes hierarchical headings, API signatures, parameter lists, and multi-line code blocks. Splitting purely on fixed character counts often detaches a code snippet from the heading or explanation describing it.

### Two-Stage Structure-Aware Splitting
1. **Stage 1 — Markdown Header Splitting (`MarkdownHeaderTextSplitter`)**: Split documents on `#`, `##`, and `###` boundaries first. This preserves the section hierarchy (`h1`, `h2`, `h3`) inside each chunk's metadata so citations can reference exact sections (e.g., `fastapi_guide.md > Dependency Injection`).
2. **Stage 2 — Recursive Character Splitting (`RecursiveCharacterTextSplitter`)**: Sub-split any large section using `chunk_size=800` characters and `chunk_overlap=120` characters (~15% overlap), prioritizing paragraph breaks (`\n\n`), line breaks (`\n`), and sentence boundaries before falling back to spaces.

### Choosing Chunk Size and Overlap
- **Too small (< 300 chars)**: Fragments code examples and loses surrounding context needed for accurate LLM grading.
- **Too large (> 1500 chars)**: Dilutes embedding specificity with multiple unrelated subtopics, lowering top-k precision and increasing LLM token latency during grading.
- **Sweet spot (600–1000 chars with 10–15% overlap)**: Fits 1–2 cohesive concepts or a full code block while keeping cosine/L2 similarity sharp and preserving continuity across chunk boundaries.

## Avoiding Duplicate Chunks on Re-Ingestion

When re-ingesting an updated document or running startup ingestion repeatedly:
- Compute a deterministic `doc_id` (e.g., SHA-256 hash of normalized source name) and deterministic chunk IDs (`f"{doc_id}_chunk_{i}"`).
- Delete existing vectors matching `where={"doc_id": doc_id}` before inserting new chunks, or upsert with deterministic IDs so the vector store does not accumulate duplicate chunks that crowd out top-k retrieval results.

## Troubleshooting ChromaDB

### SQLite Version or File Lock Errors
ChromaDB uses SQLite under the hood for metadata persistence. Avoid running multiple separate processes writing simultaneously to the same `persist_directory` without coordination; share a single singleton vector store instance inside your FastAPI application state.

### Empty Retrieval Results
Verify that:
1. The same embedding model (`sentence-transformers/all-MiniLM-L6-v2`) is used for both ingestion and querying.
2. The `collection_name` and `persist_directory` match between your ingestion script and your API server.
