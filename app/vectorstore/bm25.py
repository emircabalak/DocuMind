import pickle
import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import settings


def _index_path(collection_name: str) -> Path:
    return Path(settings.bm25_index_dir) / f"{collection_name}.pkl"


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def build_bm25_index(docs: List[Document], collection_name: str) -> None:
    """Add docs to the collection's index. BM25 statistics need the whole corpus, so the index is
    rebuilt over old + new docs (it used to be overwritten with only the newest upload)."""
    # ponytail: read-modify-write without a lock; two concurrent ingests into one collection can
    # drop one batch. Add a file lock if the worker ever runs with concurrency > 1 per collection.
    Path(settings.bm25_index_dir).mkdir(parents=True, exist_ok=True)
    path = _index_path(collection_name)
    if path.exists():
        with open(path, "rb") as f:
            docs = pickle.load(f)["docs"] + list(docs)
    index = BM25Okapi([_tokenize(doc.page_content) for doc in docs])
    with open(path, "wb") as f:
        pickle.dump({"index": index, "docs": docs}, f)


def bm25_search(query: str, collection_name: str, k: int = 4) -> List[Document]:
    path = _index_path(collection_name)
    if not path.exists():
        return []
    with open(path, "rb") as f:
        data = pickle.load(f)
    scores = data["index"].get_scores(_tokenize(query))
    top_k = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
    return [data["docs"][i] for i, _ in top_k]


def delete_bm25_index(collection_name: str) -> None:
    path = _index_path(collection_name)
    if path.exists():
        path.unlink()
