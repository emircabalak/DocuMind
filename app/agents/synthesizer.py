from langchain_core.prompts import PromptTemplate

from app.agents.graph import RAGState
from app.rag.chain import _get_llm

_PROMPT = PromptTemplate(
    input_variables=["history", "query_type", "context", "question"],
    template=(
        "You are a precise, helpful assistant.\n\n"
        "Previous conversation:\n{history}\n\n"
        "Use ONLY the context below to answer. "
        "Cite the source document name and page number for each claim.\n"
        "Query type: {query_type}\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\nAnswer:"
    ),
)


def synthesize_answer(state: RAGState) -> RAGState:
    context = "\n\n---\n\n".join(doc.page_content for doc in state["retrieved_docs"])
    prompt_text = _PROMPT.format(
        history=state.get("conversation_history", ""),
        query_type=state.get("query_type", "factual"),
        context=context,
        question=state["query"],
    )
    result = _get_llm().invoke(prompt_text)
    state["answer"] = result.content
    state["sources"] = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "?"),
            "excerpt": doc.page_content[:200],
        }
        for doc in state["retrieved_docs"]
    ]
    return state
