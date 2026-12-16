"""Self-corrective LangGraph RAG workflow for technical documentation Q&A."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from app.config import Settings, get_settings
from app.state import (
    DocumentGradeOutput,
    GradedChunkResult,
    HallucinationCheckOutput,
    QueryAnalysisOutput,
    QueryRewriteOutput,
    RAGState,
    RetrievedChunk,
)


def create_llm(settings: Settings | None = None) -> ChatGoogleGenerativeAI:
    """Instantiate the configured Gemini chat model."""
    cfg = settings or get_settings()
    if not cfg.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Set it in .env or environment variables."
        )
    return ChatGoogleGenerativeAI(
        model=cfg.gemini_model,
        google_api_key=cfg.google_api_key,
    )


def _format_history(chat_history: list[dict[str, str]]) -> str:
    if not chat_history:
        return "None"
    lines = [f"{turn['role'].upper()}: {turn['content']}" for turn in chat_history[-6:]]
    return "\n".join(lines)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] Source: {chunk['source']} | Section: {chunk['section']}\n"
            f"{chunk['content']}"
        )
    return "\n\n---\n\n".join(blocks)


def _extract_text(response: Any) -> str:
    """Extract plain text from string or multimodal block-list LLM responses."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        joined = "".join(parts).strip()
        if joined:
            return joined
    text_attr = getattr(response, "text", None)
    if isinstance(text_attr, str) and text_attr.strip():
        return text_attr.strip()
    return str(content).strip()


def _invoke_structured(llm: Any, schema: type[Any], messages: list[Any]) -> Any:
    """Invoke LLM with structured output binding."""
    structured = llm.with_structured_output(schema)
    return structured.invoke(messages)


def _batch_structured(
    llm: Any, schema: type[Any], message_batches: list[list[Any]]
) -> list[Any]:
    """Batch-invoke LLM with structured output, falling back to sequential if needed."""
    if not message_batches:
        return []
    structured = llm.with_structured_output(schema)
    if hasattr(structured, "batch"):
        try:
            results = structured.batch(message_batches, config={"max_concurrency": 4})
            if len(results) == len(message_batches) and all(r is not None for r in results):
                return results
        except Exception:
            pass
    return [structured.invoke(msgs) for msgs in message_batches]


def build_rag_graph(
    llm: Any,
    vector_store: Any,
    enable_hallucination_check: bool = True,
    max_hallucination_retries: int = 1,
):
    """Build and compile the self-corrective LangGraph RAG StateGraph."""

    def analyze_query(state: RAGState) -> dict[str, Any]:
        """Node 1: Rewrite/expand the question and classify its query type."""
        question = state["question"]
        history_text = _format_history(state.get("chat_history", []))

        system_prompt = (
            "You are a technical query analyzer for a Python/AI developer documentation RAG system. "
            "Given the user's question and optional prior conversation history:\n"
            "1. Resolve any pronouns or follow-up references using the chat history.\n"
            "2. Expand technical terms, acronyms, and library concepts to maximize vector retrieval recall.\n"
            "3. Classify the query into one of: 'conceptual', 'how-to', 'troubleshooting', or 'api_reference'."
        )
        user_prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Current Question: {question}"
        )

        try:
            analysis: QueryAnalysisOutput = _invoke_structured(
                llm,
                QueryAnalysisOutput,
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
            )
            rewritten = analysis.rewritten_query.strip() or question
            query_type = analysis.query_type
        except Exception:
            rewritten = question
            query_type = "conceptual"

        return {
            "rewritten_query": rewritten,
            "query_type": query_type,
            "retry_count": state.get("retry_count", 0),
            "generation_attempts": state.get("generation_attempts", 0),
            "fallback_used": False,
            "workflow_trace": ["analyze_query"],
        }

    def retrieve(state: RAGState) -> dict[str, Any]:
        """Node 2: Perform similarity search in ChromaDB and return chunks with metadata."""
        query = state.get("rewritten_query") or state["question"]
        top_k = state.get("top_k", 4)
        retry_count = state.get("retry_count", 0)

        results = vector_store.similarity_search_with_score(query, k=top_k)
        chunks: list[RetrievedChunk] = []
        for doc, score in results:
            meta = doc.metadata or {}
            chunks.append(
                RetrievedChunk(
                    content=doc.page_content,
                    source=str(meta.get("source", "unknown")),
                    section=str(meta.get("section", "General")),
                    doc_id=str(meta.get("doc_id", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(float(score), 4),
                )
            )

        trace_label = "retrieve" if retry_count == 0 else f"retrieve(retry={retry_count})"
        return {
            "documents": chunks,
            "workflow_trace": [trace_label],
        }

    def grade_documents(state: RAGState) -> dict[str, Any]:
        """Node 3: Self-corrective LLM grading of each retrieved chunk."""
        question = state["question"]
        documents = state.get("documents", [])

        if not documents:
            return {
                "relevant_documents": [],
                "graded_results": [],
                "workflow_trace": ["grade_documents(0/0)"],
            }

        system_prompt = (
            "You are a strict relevance grader for a technical documentation RAG pipeline. "
            "Assess whether the provided documentation chunk contains concrete facts, code examples, "
            "or explanations relevant to answering the user's question. "
            "Return 'relevant' if it helps answer the question (even partially), otherwise 'irrelevant'."
        )

        message_batches = [
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"User Question: {question}\n\n"
                        f"Document Source: {doc['source']} ({doc['section']})\n"
                        f"Document Chunk:\n{doc['content']}"
                    )
                ),
            ]
            for doc in documents
        ]

        relevant_docs: list[RetrievedChunk] = []
        graded_results: list[GradedChunkResult] = []

        try:
            grades: list[DocumentGradeOutput] = _batch_structured(
                llm, DocumentGradeOutput, message_batches
            )
            for doc, grade in zip(documents, grades):
                graded_results.append(
                    GradedChunkResult(
                        source=doc["source"],
                        section=doc["section"],
                        grade=grade.binary_score,
                        reason=grade.reason,
                    )
                )
                if grade.binary_score == "relevant":
                    relevant_docs.append(doc)
        except Exception:
            # Conservative fallback if grading call fails unexpectedly
            for doc in documents:
                relevant_docs.append(doc)
                graded_results.append(
                    GradedChunkResult(
                        source=doc["source"],
                        section=doc["section"],
                        grade="relevant",
                        reason="Fallback acceptance due to grader error.",
                    )
                )

        return {
            "relevant_documents": relevant_docs,
            "graded_results": graded_results,
            "workflow_trace": [f"grade_documents({len(relevant_docs)}/{len(documents)})"],
        }

    def rewrite_query(state: RAGState) -> dict[str, Any]:
        """Reformulate the query when all retrieved chunks fail relevance grading."""
        question = state["question"]
        prev_query = state.get("rewritten_query", question)
        next_retry = state.get("retry_count", 0) + 1

        system_prompt = (
            "The previous vector search query failed to retrieve relevant technical documentation. "
            "Rewrite the query using alternative terminology, broader library concepts, or specific API names "
            "to improve recall on the next retrieval pass."
        )
        user_prompt = (
            f"Original Question: {question}\n"
            f"Previous Search Query: {prev_query}\n"
            f"Retry Attempt: {next_retry}"
        )

        try:
            rewritten: QueryRewriteOutput = _invoke_structured(
                llm,
                QueryRewriteOutput,
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
            )
            new_query = rewritten.rewritten_query.strip() or question
        except Exception:
            new_query = question

        return {
            "rewritten_query": new_query,
            "retry_count": next_retry,
            "workflow_trace": [f"rewrite_query(retry={next_retry})"],
        }

    def generate(state: RAGState) -> dict[str, Any]:
        """Node 4: Generate a grounded answer with inline citations."""
        question = state["question"]
        query_type = state.get("query_type", "conceptual")
        relevant_docs = state.get("relevant_documents", [])
        attempts = state.get("generation_attempts", 0) + 1
        history_text = _format_history(state.get("chat_history", []))
        context_text = _format_context(relevant_docs)

        strict_note = (
            "\nIMPORTANT: Your previous draft contained claims not strictly supported by the sources. "
            "State ONLY facts directly present in the numbered context blocks."
            if attempts > 1
            else ""
        )

        system_prompt = (
            "You are a precise technical documentation assistant. "
            f"The user's question is classified as '{query_type}'. "
            "Answer clearly and concisely using ONLY the retrieved documentation chunks below. "
            "Cite supporting chunks inline using bracketed numbers like [1] or [2] matching the context blocks. "
            "Include code snippets verbatim from the context when helpful. "
            "If part of the question cannot be answered from the provided context, explicitly say so."
            f"{strict_note}"
        )
        user_prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Question: {question}\n\n"
            f"Retrieved Context:\n{context_text}"
        )

        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        answer_text = _extract_text(response)

        sources = [
            {
                "citation_id": idx,
                "source": chunk["source"],
                "section": chunk["section"],
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk["chunk_index"],
                "score": chunk["score"],
                "excerpt": chunk["content"][:220].strip(),
            }
            for idx, chunk in enumerate(relevant_docs, start=1)
        ]

        return {
            "generation": answer_text,
            "sources": sources,
            "generation_attempts": attempts,
            "fallback_used": False,
            "workflow_trace": ["generate"],
        }

    def check_hallucination(state: RAGState) -> dict[str, Any]:
        """Bonus Node: Verify that the generated answer is grounded in retrieved context."""
        relevant_docs = state.get("relevant_documents", [])
        answer = state.get("generation", "")

        if not enable_hallucination_check or not relevant_docs or not answer:
            return {
                "is_grounded": True,
                "hallucination_reason": "Verification skipped or not applicable.",
                "workflow_trace": ["check_hallucination(skipped)"],
            }

        context_text = _format_context(relevant_docs)
        system_prompt = (
            "You are a groundedness verifier (Self-RAG). Determine whether the assistant's answer "
            "is factually supported by the retrieved documentation chunks. "
            "Return 'yes' if all technical claims are grounded in the context, or 'no' if it hallucinates "
            "unsupported APIs, parameters, or claims."
        )
        user_prompt = (
            f"Retrieved Context:\n{context_text}\n\n"
            f"Generated Answer:\n{answer}"
        )

        try:
            verdict: HallucinationCheckOutput = _invoke_structured(
                llm,
                HallucinationCheckOutput,
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
            )
            grounded = verdict.is_grounded == "yes"
            reason = verdict.reason
        except Exception:
            grounded = True
            reason = "Groundedness check skipped due to verifier error."

        return {
            "is_grounded": grounded,
            "hallucination_reason": reason,
            "workflow_trace": [f"check_hallucination(grounded={grounded})"],
        }

    def fallback_response(state: RAGState) -> dict[str, Any]:
        """Fallback Node: Return an honest 'insufficient context' response after exhausting retries."""
        question = state["question"]
        rewritten = state.get("rewritten_query", question)
        retries = state.get("retry_count", 0)

        message = (
            "I couldn't find enough relevant information in the indexed technical documentation "
            f"to reliably answer: \"{question}\".\n\n"
            f"I searched using \"{rewritten}\" across {retries + 1} retrieval attempt(s), "
            "but none of the retrieved chunks passed relevance grading. "
            "Please ingest relevant documentation via POST /ingest or rephrase your question."
        )
        return {
            "generation": message,
            "sources": [],
            "fallback_used": True,
            "is_grounded": True,
            "hallucination_reason": "Fallback response requires no retrieved claims.",
            "workflow_trace": ["fallback_response"],
        }

    def route_after_grading(state: RAGState) -> str:
        """Conditional edge: generate if relevant chunks exist, else rewrite up to max_retries, else fallback."""
        if state.get("relevant_documents"):
            return "generate"
        if state.get("retry_count", 0) < state.get("max_retries", 2):
            return "rewrite_query"
        return "fallback_response"

    def route_after_hallucination(state: RAGState) -> str:
        """Conditional edge: accept grounded answer, or regenerate once if ungrounded."""
        if state.get("is_grounded", True):
            return "done"
        if state.get("generation_attempts", 1) <= max_hallucination_retries:
            return "regenerate"
        return "done"

    builder = StateGraph(RAGState)
    builder.add_node("analyze_query", analyze_query)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate", generate)
    builder.add_node("check_hallucination", check_hallucination)
    builder.add_node("fallback_response", fallback_response)

    builder.add_edge(START, "analyze_query")
    builder.add_edge("analyze_query", "retrieve")
    builder.add_edge("retrieve", "grade_documents")

    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "fallback_response": "fallback_response",
        },
    )
    builder.add_edge("rewrite_query", "retrieve")

    if enable_hallucination_check:
        builder.add_edge("generate", "check_hallucination")
        builder.add_conditional_edges(
            "check_hallucination",
            route_after_hallucination,
            {
                "done": END,
                "regenerate": "generate",
            },
        )
    else:
        builder.add_edge("generate", END)

    builder.add_edge("fallback_response", END)
    return builder.compile()
