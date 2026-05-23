from app.agents.graph import RAGState
from app.rag.chain import _get_llm

_VALID_TYPES = {"factual", "analytical", "comparison", "summarization"}


def route_query(state: RAGState) -> RAGState:
    llm = _get_llm()
    result = llm.invoke(
        "Classify this query into one of: factual, analytical, comparison, summarization. "
        f"Reply with just the single word.\n\nQuery: {state['query']}"
    )
    query_type = result.content.strip().lower()
    state["query_type"] = query_type if query_type in _VALID_TYPES else "factual"
    return state
