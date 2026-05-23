from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

_model = None


def _get_reranker() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _model


def rerank(query: str, docs: List[Document], top_k: int = 4) -> List[Document]:
    if not docs:
        return docs
    pairs = [(query, doc.page_content) for doc in docs]
    scores = _get_reranker().predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_k]]
