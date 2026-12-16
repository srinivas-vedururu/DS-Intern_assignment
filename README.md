# RAG-Based Technical Documentation Assistant

A self-corrective Retrieval-Augmented Generation (RAG) assistant for technical documentation, built with **Python**, **LangGraph**, **ChromaDB**, **HuggingFace Sentence-Transformers**, **Google Gemini**, and **FastAPI**.

---

## Project Overview

This application answers natural-language questions over a curated corpus of Python/AI technical documentation (and supports live ingestion of additional files or URLs). Instead of a naive retrieve-then-generate chain, it runs a cyclic **LangGraph `StateGraph`** that:

1. **Analyzes & expands** the incoming question (resolving follow-ups from session history and classifying query intent).
2. **Retrieves** top-$k$ candidate chunks with metadata from a persistent **ChromaDB** vector store.
3. **Grades each retrieved chunk** with an LLM (`relevant` vs. `irrelevant`) to filter out retrieval noise.
4. **Self-corrects** via conditional routing: if no chunks pass grading, it rewrites the query and retries retrieval up to `max_retries`, falling back to an honest "insufficient context" response if retries are exhausted.
5. **Generates** a cited answer grounded in the surviving chunks.
6. **Verifies groundedness** (Self-RAG hallucination check) and regenerates once with stricter grounding constraints if unsupported claims are detected.

It also includes a lightweight interactive **Web UI** served directly at `/` alongside the FastAPI REST endpoints.

---

## Architecture

### LangGraph Workflow

```mermaid
flowchart TD
    S([START]) --> A[Node 1: analyze_query<br/>Rewrite/expand + classify intent]
    A --> R[Node 2: retrieve<br/>ChromaDB top-k similarity search]
    R --> G[Node 3: grade_documents<br/>LLM relevance grading per chunk]
    G -->|relevant_documents non-empty| GEN[Node 4: generate<br/>Grounded answer + inline citations]
    G -->|empty & retry_count < max_retries| RW[rewrite_query<br/>Increment retry_count + broaden terms]
    RW --> R
    G -->|empty & retry_count >= max_retries| FB[fallback_response<br/>Honest insufficient-context message]
    GEN --> HC[Bonus Node: check_hallucination<br/>Verify answer grounded in context]
    HC -->|is_grounded = True or max_attempts| E([END])
    HC -->|is_grounded = False & can retry| GEN
    FB --> E
```

### Project Structure

```text
rag-documentation-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py           # Pydantic Settings (.env / environment configuration)
│   ├── state.py            # LangGraph RAGState TypedDict & Pydantic structured schemas
│   ├── ingestion.py        # Loaders (MD/TXT/HTML/PDF/URL), two-stage splitter, ChromaDB & registry
│   ├── graph.py            # Self-corrective LangGraph StateGraph & conditional routing
│   ├── memory.py           # Session conversation memory & JSONL feedback persistence
│   ├── schemas.py          # FastAPI request/response Pydantic models
│   ├── main.py             # FastAPI endpoints, lifespan startup auto-ingestion, Web UI route
│   └── static/
│       └── index.html      # Minimal interactive Q&A, ingestion, trace, and feedback UI
├── data/
│   └── corpus/             # 4 local technical documentation guides (FastAPI, LangGraph, Pydantic v2, ChromaDB)
├── scripts/
│   └── ingest_corpus.py    # Standalone CLI corpus ingestion script
├── tests/
│   ├── test_ingestion.py   # Chunking, deduplication, and loader tests
│   ├── test_graph.py       # LangGraph routing, retry loop, fallback, and hallucination tests
│   └── test_api.py         # FastAPI endpoint integration tests
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Prerequisites
- Python **3.11+** (tested on Python 3.12)
- A Google Gemini API key (`GOOGLE_API_KEY`)

### 2. Create & Activate Virtual Environment

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

Key environment variables:
- `GOOGLE_API_KEY`: Your Gemini API key (**required** for live LLM calls).
- `GEMINI_MODEL`: Defaults to `gemini-3.5-flash-lite`.
- `EMBEDDING_MODEL`: Defaults to `sentence-transformers/all-MiniLM-L6-v2`.
- `AUTO_INGEST_ON_STARTUP`: Defaults to `true` (automatically indexes `data/corpus/` if the registry is empty).

---

## Running the Application

### Option A: Run Ingestion Explicitly + Start Server

```bash
python scripts/ingest_corpus.py
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Option B: Start Server Directly (Auto-Ingests Corpus on First Startup)

```bash
uvicorn app.main:app --reload
```

Once running:
- **Interactive Web UI**: `http://localhost:8000/`
- **Swagger / OpenAPI Docs**: `http://localhost:8000/docs`

### Running Tests

```bash
pytest -v
```

All unit and API integration tests run cleanly offline using deterministic mocks/in-memory stubs.

---

## API Reference & Example Requests

### 1. `POST /query` — Ask a Question

**Request:**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does LangGraph prevent infinite loops in conditional edges?",
    "session_id": "demo-session-1",
    "top_k": 4,
    "max_retries": 2,
    "include_trace": true
  }'
```

**Response (`200 OK`):**
```json
{
  "query_id": "8e1d9a48-7b16-432b-9f91-8f2f582be112",
  "question": "How does LangGraph prevent infinite loops in conditional edges?",
  "rewritten_query": "LangGraph StateGraph conditional edges prevent infinite loops retry_count max_retries GraphRecursionError",
  "query_type": "how-to",
  "answer": "LangGraph prevents infinite loops by tracking a retry counter (such as `retry_count`) in the state schema, incrementing it in the rewrite node, and enforcing a bounded `max_retries` check in the conditional routing function [1].",
  "sources": [
    {
      "citation_id": 1,
      "source": "langgraph_guide.md",
      "section": "LangGraph Workflow & StateGraph Reference > Conditional Edges and Self-Corrective Loops > Preventing Infinite Loops",
      "doc_id": "5c4e2a1f9d73b810",
      "chunk_index": 3,
      "score": 0.412,
      "excerpt": "Always enforce a strict retry counter (`retry_count`) in the state schema..."
    }
  ],
  "retry_count": 0,
  "fallback_used": false,
  "is_grounded": true,
  "hallucination_reason": "All claims about retry_count and max_retries are supported by chunk [1].",
  "workflow_trace": [
    "analyze_query",
    "retrieve",
    "grade_documents(2/4)",
    "generate",
    "check_hallucination(grounded=True)"
  ],
  "graded_documents": [
    {
      "source": "langgraph_guide.md",
      "section": "LangGraph Workflow & StateGraph Reference > Conditional Edges and Self-Corrective Loops > Preventing Infinite Loops",
      "grade": "relevant",
      "reason": "Explains retry_count and max_retries to avoid infinite loops."
    }
  ]
}
```

### 2. `POST /ingest` — Ingest Files or URLs

**Upload files (`multipart/form-data`):**
```bash
curl -X POST "http://localhost:8000/ingest" \
  -F "files=@data/corpus/fastapi_guide.md"
```

**Ingest URLs or custom text (`application/json`):**
```bash
curl -X POST "http://localhost:8000/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "urls": ["https://fastapi.tiangolo.com/tutorial/first-steps/"],
    "documents": [{"source": "custom_notes.md", "content": "# Custom Notes\n\nYour text here."}]
  }'
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "documents_ingested": 1,
  "total_chunks_added": 7,
  "results": [
    {
      "doc_id": "a1b2c3d4e5f60718",
      "source": "fastapi_guide.md",
      "source_type": "markdown",
      "chunks_indexed": 7,
      "ingested_at": "2026-12-16T08:15:00+00:00"
    }
  ],
  "errors": []
}
```

### 3. `GET /documents` — List Indexed Corpus

```bash
curl "http://localhost:8000/documents"
```

**Response (`200 OK`):**
```json
{
  "total_documents": 4,
  "total_chunks": 24,
  "documents": [
    {
      "doc_id": "a1b2c3d4e5f60718",
      "source": "fastapi_guide.md",
      "source_type": "markdown",
      "chunk_count": 7,
      "char_count": 4120,
      "ingested_at": "2026-12-16T08:15:00+00:00"
    }
  ]
}
```

### 4. `GET /documents/{doc_id}`, `PUT /documents/{doc_id}`, `DELETE /documents/{doc_id}`, & `POST /documents/reset`

- **Inspect a document's full text**: `GET /documents/{doc_id}`
- **Modify & re-index a document**: `PUT /documents/{doc_id}` with `{"source": "optional_name.md", "content": "...updated text..."}`
- **Delete one document**: `DELETE /documents/{doc_id}`
- **Clear or reset the entire corpus**:
  ```bash
  # Wipe all indexed documents cleanly
  curl -X POST "http://localhost:8000/documents/reset" -H "Content-Type: application/json" -d '{"reingest_default": false}'

  # Clear and restore the default corpus in data/corpus/
  curl -X POST "http://localhost:8000/documents/reset" -H "Content-Type: application/json" -d '{"reingest_default": true}'
  ```

### 5. `POST /feedback` — Submit Answer Feedback

```bash
curl -X POST "http://localhost:8000/feedback" \
  -H "Content-Type: application/json" \
  -d '{
    "rating": "up",
    "query_id": "8e1d9a48-7b16-432b-9f91-8f2f582be112",
    "comment": "Accurate answer with exact section citation."
  }'
```

**Response (`201 Created`):**
```json
{
  "status": "recorded",
  "feedback": {
    "rating": "up",
    "query_id": "8e1d9a48-7b16-432b-9f91-8f2f582be112",
    "comment": "Accurate answer with exact section citation.",
    "created_at": "2026-12-16T08:16:12+00:00"
  }
}
```

---

## Design Decisions & Tradeoffs

### 1. State Schema & Retry Bounds (`app/state.py`, `app/graph.py`)
- **`RAGState` (`TypedDict`)** explicitly separates raw `question`, `rewritten_query`, `query_type`, retrieved `documents`, filtered `relevant_documents`, per-chunk `graded_results`, `retry_count`, `generation_attempts`, and an append-only `workflow_trace: Annotated[list[str], operator.add]`.
- **Bounded self-correction**: `route_after_grading` only loops to `rewrite_query` when `relevant_documents` is empty *and* `retry_count < max_retries` (default `2`), preventing runaway latency/token costs or `GraphRecursionError`. Similarly, `check_hallucination` allows at most `max_hallucination_retries=1` regeneration attempt.
- **Tradeoff**: Grading every retrieved chunk independently improves precision and filters out context distractors, at the cost of extra LLM calls. We mitigate latency by using `gemini-3.5-flash-lite` and running chunk grading concurrently via LangChain's `.batch(..., max_concurrency=4)`.

### 2. Chunking & Embedding Strategy (`app/ingestion.py`)
- **Two-stage Markdown-aware chunking**: Technical docs combine hierarchical headings with code snippets. First splitting with `MarkdownHeaderTextSplitter` (`#`, `##`, `###`) preserves exact section breadcrumbs (`h1 > h2 > h3`) in chunk metadata for accurate citations. Then `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=120`, ~15% overlap) keeps each chunk focused on 1–2 concepts or a full code block without fragmenting explanations across boundaries.
- **Idempotent indexing**: Each source gets a deterministic `doc_id` (SHA-256 prefix of normalized source name) and existing chunks for that `doc_id` are deleted before re-insertion so re-ingesting never creates duplicate chunks.
- **Embeddings & Vector Store**: `sentence-transformers/all-MiniLM-L6-v2` runs locally for zero embedding API cost and fast startup, paired with persistent **ChromaDB** (`./chroma_db`). Tradeoff: `all-MiniLM-L6-v2` (384-dim) is lightweight and fast on CPU, though larger code-specialized embedding models (e.g., `text-embedding-004` or `BAAI/bge-base-en-v1.5`) could improve recall on dense code signatures.

### 3. API Ergonomics & Reliability (`app/main.py`)
- **Dual-format `POST /ingest`**: Accepts both `multipart/form-data` (for file uploads and form URLs) and `application/json` (for `{"urls": [...]}`) so callers never hit unexpected `415`/`422` errors.
- **Non-blocking async execution**: Blocking embedding/LLM/ChromaDB calls are offloaded with `asyncio.to_thread(...)` inside `async def` FastAPI routes so the ASGI event loop stays responsive.
- **Assumptions**:
  - Conversation memory (`ConversationMemory`) and document metadata (`doc_registry.json`) target single-worker local deployment; a multi-worker production deployment would back both with Redis/PostgreSQL.
  - Web search fallback was intentionally omitted in favor of strict corpus grounding and an honest fallback response when the corpus lacks coverage.

### 4. What We Would Improve With More Time
1. **Hybrid Retrieval (BM25 + Dense + Cross-Encoder Reranking)**: Technical queries often contain exact symbol names (`HTTP_422_UNPROCESSABLE_ENTITY`, `GraphRecursionError`) where lexical BM25 + dense vector fusion (RRF) outperforms pure dense embeddings.
2. **Optional Web Search Fallback**: Integrate Tavily/Serper as a configurable branch from `fallback_response` when corpus coverage is insufficient.
3. **Evaluation Harness (RAGAS / TruLens)**: Add an automated benchmark dataset measuring retrieval recall@k, faithfulness, and answer relevance across query types.
4. **Streaming Responses (SSE)**: Stream LangGraph node transitions (`astream_events`) and tokens to the Web UI for lower perceived latency.
<div align="center">

## Thank You : )
Vedururu Srinivasa Rao
</div>