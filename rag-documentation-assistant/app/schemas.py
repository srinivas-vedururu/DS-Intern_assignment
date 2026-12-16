"""Pydantic request and response schemas for the FastAPI service."""

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(..., min_length=2, max_length=2000, description="Natural language question.")
    session_id: str | None = Field(default=None, description="Optional session ID for conversation memory.")
    top_k: int = Field(default=4, ge=1, le=15, description="Number of chunks to retrieve per pass.")
    max_retries: int = Field(default=2, ge=0, le=5, description="Max query-rewrite retries when no chunks pass grading.")
    include_trace: bool = Field(default=True, description="Include node execution trace and grading details.")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned


class SourceCitation(BaseModel):
    """Citation metadata for a retrieved and relevant chunk."""

    citation_id: int
    source: str
    section: str
    doc_id: str
    chunk_index: int
    score: float
    excerpt: str


class GradedDocumentSummary(BaseModel):
    """Observability summary for a single graded chunk."""

    source: str
    section: str
    grade: Literal["relevant", "irrelevant"]
    reason: str


class QueryResponse(BaseModel):
    """Response payload for POST /query."""

    query_id: str
    question: str
    rewritten_query: str
    query_type: str
    answer: str
    sources: list[SourceCitation]
    retry_count: int
    fallback_used: bool
    is_grounded: bool | None = None
    hallucination_reason: str | None = None
    workflow_trace: list[str] | None = None
    graded_documents: list[GradedDocumentSummary] | None = None


class CustomDocumentInput(BaseModel):
    """Direct text/markdown document payload for POST /ingest."""

    source: str = Field(..., min_length=1, max_length=255, description="Document name, e.g. 'notes.md'.")
    content: str = Field(..., min_length=1, description="Full text or Markdown content of the document.")

    @field_validator("source", "content")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class IngestUrlRequest(BaseModel):
    """JSON request payload for POST /ingest with URLs and/or custom documents."""

    urls: list[str] = Field(default_factory=list, description="List of HTTP/HTTPS documentation URLs to ingest.")
    documents: list[CustomDocumentInput] = Field(
        default_factory=list,
        description="List of custom text/markdown documents to create or overwrite.",
    )


class IngestedDocResult(BaseModel):
    """Summary of one ingested document."""

    doc_id: str
    source: str
    source_type: str
    chunks_indexed: int
    ingested_at: str


class IngestResponse(BaseModel):
    """Response payload for POST /ingest."""

    status: str
    documents_ingested: int
    total_chunks_added: int
    results: list[IngestedDocResult]
    errors: list[dict[str, str]] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    """Metadata entry returned by GET /documents."""

    doc_id: str
    source: str
    source_type: str
    chunk_count: int
    char_count: int
    ingested_at: str


class DocumentDetailResponse(DocumentInfo):
    """Detailed document metadata plus editable full text returned by GET /documents/{doc_id}."""

    content: str


class DocumentUpdateRequest(BaseModel):
    """Request payload for PUT /documents/{doc_id}."""

    content: str = Field(..., min_length=1, description="Updated document text or Markdown content.")
    source: str | None = Field(default=None, max_length=255, description="Optional updated document name.")
    source_type: str | None = Field(default=None, max_length=50, description="Optional source type override.")

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document content cannot be blank.")
        return value


class ResetRequest(BaseModel):
    """Request payload for POST /documents/reset."""

    reingest_default: bool = Field(
        default=False,
        description="If true, re-ingests the default corpus directory after clearing the index.",
    )


class ResetResponse(BaseModel):
    """Response payload for POST /documents/reset."""

    status: str
    cleared_documents: int
    cleared_chunks: int
    reingested_documents: int
    reingested_chunks: int
    results: list[IngestedDocResult] = Field(default_factory=list)


class DocumentsListResponse(BaseModel):
    """Response payload for GET /documents."""

    total_documents: int
    total_chunks: int
    documents: list[DocumentInfo]


class FeedbackRequest(BaseModel):
    """Request payload for POST /feedback."""

    rating: Literal["up", "down"] = Field(..., description="Thumbs up ('up') or thumbs down ('down').")
    query_id: str | None = Field(default=None, description="Optional query_id from POST /query.")
    question: str | None = Field(default=None, max_length=2000)
    answer: str | None = Field(default=None, max_length=10000)
    comment: str | None = Field(default=None, max_length=2000)


class FeedbackResponse(BaseModel):
    """Response payload for POST /feedback."""

    status: str
    feedback: dict[str, Any]
