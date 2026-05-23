import os

from celery import shared_task

from app.ingestion.chunker import chunk_documents
from app.ingestion.loader import load_document
from app.vectorstore.bm25 import build_bm25_index
from app.vectorstore.chroma import add_documents


@shared_task(bind=True, name="app.ingestion.tasks.ingest_document")
def ingest_document(self, file_path: str, filename: str, collection: str) -> dict:
    self.update_state(state="PROGRESS", meta={"step": "loading", "pct": 10})
    docs = load_document(file_path)
    for doc in docs:
        doc.metadata["source"] = filename

    self.update_state(state="PROGRESS", meta={"step": "chunking", "pct": 30})
    chunks = chunk_documents(docs)

    self.update_state(state="PROGRESS", meta={"step": "embedding", "pct": 60})
    add_documents(chunks, collection)

    self.update_state(state="PROGRESS", meta={"step": "bm25_index", "pct": 85})
    build_bm25_index(chunks, collection)

    self.update_state(state="PROGRESS", meta={"step": "cleanup", "pct": 95})
    if os.path.exists(file_path):
        os.unlink(file_path)

    return {"status": "done", "chunks": len(chunks), "collection": collection}
