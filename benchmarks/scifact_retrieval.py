"""Retrieval ablation on BEIR SciFact: does each stage of DocuMind's retriever earn its place?

Stages, using the app's own code: BM25 (app.vectorstore.bm25 tokenizer + rank_bm25), dense embeddings,
Reciprocal Rank Fusion (app.search.hybrid), CrossEncoder rerank (app.search.reranker).

Differences from the app, on purpose:
  * Dense model: BAAI/bge-small-en-v1.5, run locally, instead of OpenAI text-embedding-3-small (paid).
    Exact cosine search instead of Chroma's approximate index.
  * SciFact abstracts are short, so each document is one chunk (title + abstract), no splitting.

Two views:
  * nDCG@10 and Recall@100 with 100-deep lists, the standard BEIR setting, comparable to published numbers.
  * "as the app runs it": 8 results per retriever, fused, cut to 8, reranked to the 4 chunks the LLM sees.
    Recall@4 of that final context is what matters for answer quality.

Data (BEIR SciFact, CC BY-NC 2.0): corpus and queries parquet from huggingface.co/datasets/BeIR/scifact,
test.tsv from BeIR/scifact-qrels, in one folder.

  python benchmarks/scifact_retrieval.py --data path/to/scifact
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# ponytail: hybrid.py imports the Chroma store at module level; this benchmark never touches it
sys.modules.setdefault("app.vectorstore.chroma", types.ModuleType("app.vectorstore.chroma"))
sys.modules["app.vectorstore.chroma"].similarity_search = None
from app.search.hybrid import _reciprocal_rank_fusion  # noqa: E402
from app.search.reranker import rerank  # noqa: E402
from app.vectorstore.bm25 import _tokenize  # noqa: E402

DENSE = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's retrieval instruction


def ndcg(ranked, rel, k=10):
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    return dcg / sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))


def recall(ranked, rel, k):
    return len(set(ranked[:k]) & rel) / len(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(Path(__file__).with_name("scifact_results.json")))
    a = ap.parse_args()
    d = Path(a.data)
    corpus = pd.read_parquet(d / "corpus.parquet")
    queries = pd.read_parquet(d / "queries.parquet").set_index("_id")["text"]
    qrels = pd.read_csv(d / "test.tsv", sep="\t", dtype=str)
    qrels = qrels[qrels["score"].astype(int) > 0].groupby("query-id")["corpus-id"].apply(set)
    ids = corpus["_id"].tolist()
    texts = (corpus["title"] + " " + corpus["text"]).tolist()
    docs = [Document(page_content=t, metadata={"source": i}) for i, t in zip(ids, texts)]

    bm25 = BM25Okapi([_tokenize(t) for t in texts])
    enc = SentenceTransformer(DENSE)
    D = enc.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    Q = enc.encode([QUERY_PREFIX + queries[q] for q in qrels.index], normalize_embeddings=True)

    ranked_ids = lambda ds: [x.metadata["source"] for x in ds]
    runs = {k: [] for k in ["bm25", "dense", "hybrid (RRF)", "hybrid + rerank top 8", "hybrid + rerank top 30",
                            "dense + rerank top 30"]}
    app_r4 = {k: [] for k in ["bm25 only", "dense only", "hybrid, no rerank", "hybrid + rerank (app)"]}
    for qi, (q, rel) in enumerate(qrels.items()):
        text = queries[q]
        bm = [docs[i] for i in np.argsort(-bm25.get_scores(_tokenize(text)))[:100]]
        de = [docs[i] for i in np.argsort(-(D @ Q[qi]))[:100]]
        hy = _reciprocal_rank_fusion([de, bm])
        rr8 = rerank(text, hy[:8], top_k=8) + hy[8:]
        rr30 = rerank(text, hy[:30], top_k=30) + hy[30:]
        de30 = rerank(text, de[:30], top_k=30) + de[30:]
        for name, r in zip(runs, [bm, de, hy, rr8, rr30, de30]):
            r = ranked_ids(r)
            runs[name].append((ndcg(r, rel), recall(r, rel, 4), recall(r, rel, 100)))
        # exactly app/agents/retriever.py: hybrid_search(k=8) then rerank(top_k=4)
        h8 = _reciprocal_rank_fusion([de[:8], bm[:8]])[:8]
        for name, r in zip(app_r4, [bm[:4], de[:4], h8[:4], rerank(text, h8, top_k=4)]):
            app_r4[name].append(recall(ranked_ids(r), rel, 4))

    res = {"n_queries": len(qrels), "dense_model": DENSE,
           "beir_100_deep": {k: dict(zip(["ndcg@10", "recall@4", "recall@100"], np.mean(v, 0).round(4).tolist()))
                             for k, v in runs.items()},
           "app_recall@4": {k: round(float(np.mean(v)), 4) for k, v in app_r4.items()}}
    # paired bootstrap over queries for the two questions that decide the design
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(qrels), (20000, len(qrels)))
    for name, x, y in [("rerank (app) - hybrid, recall@4", app_r4["hybrid + rerank (app)"], app_r4["hybrid, no rerank"]),
                       ("hybrid - dense only, recall@4", app_r4["hybrid, no rerank"], app_r4["dense only"]),
                       ("hybrid - bm25 only, recall@4", app_r4["hybrid, no rerank"], app_r4["bm25 only"])]:
        diff = np.array(x) - np.array(y)
        m = diff[idx].mean(1)
        res.setdefault("paired_ci", {})[name] = [round(float(diff.mean()), 4),
                                                 round(float(np.percentile(m, 2.5)), 4),
                                                 round(float(np.percentile(m, 97.5)), 4)]
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
