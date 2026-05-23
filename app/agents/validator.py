from app.agents.graph import RAGState
from app.rag.chain import _get_llm


def validate_relevance(state: RAGState) -> RAGState:
    if not state["retrieved_docs"]:
        state["is_relevant"] = False
        state["answer"] = "No relevant documents found for this query."
        state["sources"] = []
        return state

    context_preview = state["retrieved_docs"][0].page_content[:300]
    result = _get_llm().invoke(
        "Does this context contain information relevant to the query? "
        "Reply with YES or NO only.\n\n"
        f"Query: {state['query']}\nContext: {context_preview}"
    )
    state["is_relevant"] = "yes" in result.content.lower()
    if not state["is_relevant"]:
        state["answer"] = (
            "I don't have enough information in the indexed documents to answer this question."
        )
        state["sources"] = []
    return state
