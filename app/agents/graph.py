from typing import List, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph


class RAGState(TypedDict):
    query: str
    query_type: str
    collection: str
    session_id: str
    conversation_history: str
    retrieved_docs: List[Document]
    is_relevant: bool
    answer: str
    sources: List[dict]


def create_rag_graph():
    from app.agents.retriever import retrieve_documents
    from app.agents.router import route_query
    from app.agents.synthesizer import synthesize_answer
    from app.agents.validator import validate_relevance

    graph = StateGraph(RAGState)
    graph.add_node("router", route_query)
    graph.add_node("retriever", retrieve_documents)
    graph.add_node("validator", validate_relevance)
    graph.add_node("synthesizer", synthesize_answer)

    graph.set_entry_point("router")
    graph.add_edge("router", "retriever")
    graph.add_edge("retriever", "validator")
    graph.add_conditional_edges(
        "validator",
        lambda s: "synthesizer" if s["is_relevant"] else END,
    )
    graph.add_edge("synthesizer", END)

    return graph.compile()


rag_graph = create_rag_graph()
