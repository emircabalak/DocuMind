import pickle
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import settings


def _index_path(collection_name: str) -> Path:
    return Path(settings.bm25_index_dir) / f"{collection_name}.pkl"


def build_bm25_index(docs: List[Document], collection_name: str) -> None:
    Path(settings.bm25_index_dir).mkdir(parents=True, exist_ok=True)
    corpus = [doc.page_content.split() for doc in docs]
    index = BM25Okapi(corpus)
    with open(_index_path(collection_name), "wb") as f:
        pickle.dump({"index": index, "docs": docs}, f)


def bm25_search(query: str, collection_name: str, k: int = 4) -> List[Document]:
    path = _index_path(collection_name)
    if not path.exists():
        return []
    with open(path, "rb") as f:
        data = pickle.load(f)
    scores = data["index"].get_scores(query.split())
    top_k = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
    return [data["docs"][i] for i, _ in top_k]


def delete_bm25_index(collection_name: str) -> None:
    path = _index_path(collection_name)
    if path.exists():
        path.unlink()
