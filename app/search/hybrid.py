from typing import Dict, List

from langchain_core.documents import Document

from app.vectorstore.bm25 import bm25_search
from app.vectorstore.chroma import similarity_search


def _reciprocal_rank_fusion(
    results_list: List[List[Document]], rrf_k: int = 60
) -> List[Document]:
    scores: Dict[tuple, float] = {}
    doc_map: Dict[tuple, Document] = {}

    for results in results_list:
        for rank, doc in enumerate(results):
            key = (doc.metadata.get("source"), doc.page_content)  # first 150 chars collided on shared headers
            scores[key] = scores.get(key, 0) + 1 / (rank + rrf_k)
            doc_map[key] = doc

    sorted_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [doc_map[k] for k in sorted_keys]


def hybrid_search(query: str, collection_name: str, k: int = 8) -> List[Document]:
    semantic_results = similarity_search(query, collection_name, k=k)
    bm25_results = bm25_search(query, collection_name, k=k)
    fused = _reciprocal_rank_fusion([semantic_results, bm25_results])
    return fused[:k]
