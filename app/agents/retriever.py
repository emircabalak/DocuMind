from app.agents.graph import RAGState
from app.search.hybrid import hybrid_search
from app.search.reranker import rerank


def retrieve_documents(state: RAGState) -> RAGState:
    docs = hybrid_search(state["query"], state["collection"], k=8)
    state["retrieved_docs"] = rerank(state["query"], docs, top_k=4)
    return state
