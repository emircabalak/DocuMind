import os
from typing import Any, Dict
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from app.vectorstore.embeddings import get_embeddings

_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Use the following context to answer the question.\n"
        "If the answer is not in the context, say: "
        "'I don't have enough information to answer this question.'\n"
        "Cite the source document and page when relevant.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    ),
)


def _get_llm():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
    raise ValueError(f"Unknown LLM provider: {provider}. Use 'openai' or 'google'.")


def build_rag_chain(collection_name: str) -> RetrievalQA:
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=_PERSIST_DIR,
    )
    return RetrievalQA.from_chain_type(
        llm=_get_llm(),
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": _PROMPT},
    )


def ask(chain: RetrievalQA, question: str) -> Dict[str, Any]:
    result = chain.invoke({"query": question})
    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "?"),
            "excerpt": doc.page_content[:200],
        }
        for doc in result.get("source_documents", [])
    ]
    return {"answer": result["result"], "sources": sources}
