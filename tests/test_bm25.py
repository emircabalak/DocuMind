from langchain_core.documents import Document

from app.config import settings
from app.search.hybrid import _reciprocal_rank_fusion
from app.vectorstore import bm25


def test_second_upload_keeps_first(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "bm25_index_dir", str(tmp_path))
    # 3+ docs: with 2, rank_bm25's IDF is log(1.5/1.5) = 0 for a term in one doc and every score ties
    first = [Document(page_content="Invoices are due within thirty days."),
             Document(page_content="Office hours are nine to five.")]
    bm25.build_bm25_index(first, "c")
    bm25.build_bm25_index([Document(page_content="The warranty covers two years of repairs.")], "c")
    assert "Invoices" in bm25.bm25_search("invoices due", "c", k=1)[0].page_content
    assert "warranty" in bm25.bm25_search("Warranty", "c", k=1)[0].page_content  # case-insensitive


def test_rrf_keeps_chunks_sharing_a_prefix():
    header = "Section 1. " * 20  # > 150 chars shared by both chunks
    a, b = Document(page_content=header + "alpha"), Document(page_content=header + "beta")
    assert len(_reciprocal_rank_fusion([[a, b], [b]])) == 2
