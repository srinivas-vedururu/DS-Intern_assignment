# LangGraph Workflow & StateGraph Reference

LangGraph is a library for building stateful, multi-actor, and cyclic workflows on top of LangChain using directed graphs. Unlike linear chains (DAGs), LangGraph supports loops, conditional branching, persistence, and self-correction.

## Core Concepts: State, Nodes, and Edges

A LangGraph workflow is defined using `StateGraph`:
1. **State Schema**: A `TypedDict` or Pydantic `BaseModel` defining every piece of data shared across the graph.
2. **Nodes**: Python functions (sync or async) that receive the current `state` and return a partial dictionary updating specific state keys.
3. **Edges**: Connections defining execution order—either fixed (`add_edge`) or dynamic (`add_conditional_edges`).

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class WorkflowState(TypedDict):
    question: str
    rewritten_query: str
    documents: list[str]
    retry_count: int
    answer: str
```

## Reducers and State Updates

By default, returning a key from a node overwrites the previous value of that key in `StateGraph`. When you want a node to **append** to a list (such as message history or an execution trace) instead of overwriting it, use `typing.Annotated` with `operator.add` or `langgraph.graph.message.add_messages`:

```python
from typing import Annotated
import operator

class TraceableState(TypedDict):
    steps: Annotated[list[str], operator.add]
```

With `operator.add`, if Node A returns `{"steps": ["retrieve"]}` and Node B returns `{"steps": ["grade"]}`, the final state contains `steps = ["retrieve", "grade"]`.

## Conditional Edges and Self-Corrective Loops

Conditional edges inspect the state after a node finishes and return a string key mapped to the next node. This enables self-corrective RAG patterns such as Corrective RAG (CRAG) and Adaptive RAG.

```python
def route_after_grading(state: WorkflowState) -> str:
    if state.get("relevant_documents"):
        return "generate"
    if state.get("retry_count", 0) < state.get("max_retries", 2):
        return "rewrite_query"
    return "fallback"

builder.add_conditional_edges(
    "grade_documents",
    route_after_grading,
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query",
        "fallback": "fallback_response",
    },
)
```

### Preventing Infinite Loops
Always enforce a strict retry counter (`retry_count`) in the state schema and increment it inside the query-rewriting node. Without a bounded `max_retries` check in the routing function (or LangGraph's `recursion_limit` config), cyclic graphs can hit `GraphRecursionError`.

## Corrective RAG (CRAG) & Self-RAG Patterns

- **Query Analysis**: Normalizes user queries, resolves coreferences from conversation history, expands technical acronyms, and classifies query intent (`conceptual`, `how-to`, `troubleshooting`, `api_reference`).
- **Document Grading**: Evaluates each retrieved chunk independently against the user's question using structured LLM output (`binary_score: "relevant" | "irrelevant"`). Irrelevant chunks are discarded before generation to reduce context noise.
- **Query Rewriting**: When all retrieved chunks are graded irrelevant, the original query is reformulated (broadening terms or switching synonyms) and routed back to retrieval.
- **Hallucination / Groundedness Check (Self-RAG)**: After generating an answer, a verifier node checks whether every factual claim in the answer is supported by the relevant retrieved chunks.

## Compiling and Invoking a Graph

Call `graph = builder.compile()` to produce a runnable `CompiledStateGraph`:
- `graph.invoke(initial_state)` executes the workflow synchronously and returns the final state dict.
- `await graph.ainvoke(initial_state)` executes asynchronously.
- `graph.stream(initial_state, stream_mode="updates")` yields per-node state diffs for real-time observability.

## Troubleshooting Common LangGraph Issues

### KeyError or Missing State Fields
Initialize all expected keys in the input dictionary passed to `graph.invoke(...)`, or access optional keys defensively using `state.get("key", default)` inside nodes and routers.

### GraphRecursionError
Raised when a graph exceeds the default recursion limit (25 steps). Verify that every loop branch increments a counter (`retry_count += 1`) and that the conditional router checks `retry_count < max_retries`.
