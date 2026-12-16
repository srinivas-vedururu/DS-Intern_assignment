"""LangGraph state schema and structured output models for the RAG workflow."""

import operator
from typing import Annotated, Any, Literal, TypedDict
from pydantic import BaseModel, Field

QueryType = Literal["conceptual", "how-to", "troubleshooting", "api_reference"]


class QueryAnalysisOutput(BaseModel):
    """Structured output from Node 1 (Query Analysis)."""

    rewritten_query: str = Field(
        description=(
            "Search-optimized technical query with synonyms, expanded acronyms, "
            "and resolved follow-up context."
        )
    )
    query_type: QueryType = Field(
        description="Classification of the user's question intent."
    )


class DocumentGradeOutput(BaseModel):
    """Structured relevance grade for a single retrieved chunk."""

    binary_score: Literal["relevant", "irrelevant"] = Field(
        description="'relevant' if the chunk contains information useful to answer the question, else 'irrelevant'."
    )
    reason: str = Field(
        description="Concise 1-sentence justification for the relevance decision."
    )


class QueryRewriteOutput(BaseModel):
    """Structured output when reformulating a query after failed retrieval."""

    rewritten_query: str = Field(
        description="Alternative technical search query using broader or different terminology."
    )


class HallucinationCheckOutput(BaseModel):
    """Structured output for Self-RAG groundedness verification."""

    is_grounded: Literal["yes", "no"] = Field(
        description="'yes' if the answer is fully supported by the retrieved context, 'no' if it makes unsupported claims."
    )
    reason: str = Field(
        description="Brief explanation of whether the answer is grounded in the context."
    )


class RetrievedChunk(TypedDict):
    """Serializable representation of a retrieved chunk and its metadata."""

    content: str
    source: str
    section: str
    doc_id: str
    chunk_index: int
    score: float


class GradedChunkResult(TypedDict):
    """Per-chunk grading record stored for observability."""

    source: str
    section: str
    grade: Literal["relevant", "irrelevant"]
    reason: str


class RAGState(TypedDict, total=False):
    """Shared state flowing through the self-corrective LangGraph StateGraph."""

    # Input & conversation context
    question: str
    chat_history: list[dict[str, str]]
    top_k: int
    max_retries: int

    # Query analysis & rewrite tracking
    rewritten_query: str
    query_type: QueryType
    retry_count: int

    # Retrieval & grading
    documents: list[RetrievedChunk]
    relevant_documents: list[RetrievedChunk]
    graded_results: list[GradedChunkResult]

    # Generation & Self-RAG verification
    generation: str
    sources: list[dict[str, Any]]
    is_grounded: bool
    hallucination_reason: str
    generation_attempts: int
    fallback_used: bool

    # Append-only execution trace across graph nodes
    workflow_trace: Annotated[list[str], operator.add]
