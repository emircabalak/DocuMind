import os
import tempfile
from typing import List
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from app.ingestion.loader import load_document
from app.ingestion.chunker import chunk_documents
from app.vectorstore.chroma import add_documents, delete_collection, list_collections
from app.rag.chain import ask, build_rag_chain

router = APIRouter()

_ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


class QueryRequest(BaseModel):
    collection: str
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]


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

    try:
        docs = load_document(tmp_path)
        for doc in docs:
            doc.metadata["source"] = file.filename
        chunks = chunk_documents(docs)
        count = add_documents(chunks, collection)
    finally:
        os.unlink(tmp_path)

    return {"message": f"Indexed {count} chunks from '{file.filename}' into '{collection}'"}


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if req.collection not in list_collections():
        raise HTTPException(status_code=404, detail=f"Collection '{req.collection}' not found")
    chain = build_rag_chain(req.collection)
    return ask(chain, req.question)


@router.get("/collections")
async def get_collections():
    return {"collections": list_collections()}


@router.delete("/collections/{name}")
async def remove_collection(name: str):
    if name not in list_collections():
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found")
    delete_collection(name)
    return {"message": f"Collection '{name}' deleted"}
