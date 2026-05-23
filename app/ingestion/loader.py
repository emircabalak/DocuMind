import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document


def load_document(file_path: str) -> List[Document]:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(file_path)
    elif suffix in (".txt", ".md"):
        return _load_text(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def _load_pdf(file_path: str) -> List[Document]:
    from PyPDF2 import PdfReader

    reader = PdfReader(file_path)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": os.path.basename(file_path), "page": i + 1},
            ))
    return docs


def _load_text(file_path: str) -> List[Document]:
    text = Path(file_path).read_text(encoding="utf-8")
    return [Document(
        page_content=text,
        metadata={"source": os.path.basename(file_path), "page": 1},
    )]
