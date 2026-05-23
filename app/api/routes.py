import os
import tempfile
import time
from typing import List

from celery.result import AsyncResult
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.agents.graph import RAGState, rag_graph
from app.analytics.logger import log_query
from app.ingestion.tasks import ingest_document
from app.memory.session import add_turn, clear_session, format_history_for_prompt, get_history
from app.vectorstore.bm25 import delete_bm25_index
from app.vectorstore.chroma import delete_collection, list_collections

router = APIRouter()

_ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


class QueryRequest(BaseModel):
    collection: str
    question: str
    session_id: str = ""


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: str


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    collection: str = Form(...),
):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(_ALLOWED_EXTENSIONS)}",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    task = ingest_document.apply_async(args=[tmp_path, file.filename, collection])
    return {"task_id": task.id, "message": f"Indexing '{file.filename}' started"}


@router.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    result = AsyncResult(task_id)
    return {"state": result.state, "info": result.info}


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if req.collection not in list_collections():
        raise HTTPException(status_code=404, detail=f"Collection '{req.collection}' not found")

    conversation_history = format_history_for_prompt(get_history(req.session_id))

    state: RAGState = {
        "query": req.question,
        "query_type": "",
        "collection": req.collection,
        "session_id": req.session_id,
        "conversation_history": conversation_history,
        "retrieved_docs": [],
        "is_relevant": False,
        "answer": "",
        "sources": [],
    }

    t0 = time.time()
    result = rag_graph.invoke(state)
    latency_ms = (time.time() - t0) * 1000

    answer = result["answer"]
    sources = result["sources"]

    if req.session_id:
        add_turn(req.session_id, req.question, answer)

    log_query(
        collection=req.collection,
        question=req.question,
        answer_length=len(answer),
        latency_ms=latency_ms,
        session_id=req.session_id or None,
    )

    return QueryResponse(answer=answer, sources=sources, session_id=req.session_id)


@router.get("/collections")
async def get_collections():
    return {"collections": list_collections()}


@router.delete("/collections/{name}")
async def remove_collection(name: str):
    if name not in list_collections():
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found")
    delete_collection(name)
    delete_bm25_index(name)
    return {"message": f"Collection '{name}' deleted"}


@router.delete("/sessions/{session_id}")
async def remove_session(session_id: str):
    clear_session(session_id)
    return {"message": f"Session '{session_id}' cleared"}
