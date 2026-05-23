import os
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from app.vectorstore.embeddings import get_embeddings

_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


def _get_store(collection_name: str) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=_PERSIST_DIR,
    )


def add_documents(docs: List[Document], collection_name: str) -> int:
    store = _get_store(collection_name)
    store.add_documents(docs)
    return len(docs)


def similarity_search(query: str, collection_name: str, k: int = 4) -> List[Document]:
    return _get_store(collection_name).similarity_search(query, k=k)


def list_collections() -> List[str]:
    import chromadb
    client = chromadb.PersistentClient(path=_PERSIST_DIR)
    return [col.name for col in client.list_collections()]


def delete_collection(collection_name: str) -> None:
    import chromadb
    client = chromadb.PersistentClient(path=_PERSIST_DIR)
    client.delete_collection(collection_name)
