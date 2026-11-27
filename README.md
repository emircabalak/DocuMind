# DocuMind Pro

A Retrieval-Augmented Generation (RAG) app built to learn the full stack (portfolio project, no production users). Upload documents, query them through a 4-node LangGraph agent pipeline with hybrid search, maintain multi-turn conversations, evaluate answer quality with RAGAS, and monitor usage with a live analytics dashboard.

## Architecture

```
┌───────────────────────────────────────────────────────┐
│              STREAMLIT FRONTEND                       │
│   Chat (multi-turn) | Upload (async) | Analytics      │
└─────────────────────┬─────────────────────────────────┘
                     │ HTTP REST
┌─────────────────────▼─────────────────────────────────┐
│                   FASTAPI BACKEND                     │
│  /documents/upload  /tasks/{id}  /query               │
│  /collections  /analytics  /evaluation/run            │
└───┬──────────────────────────────────┬──────────────────┘
    │ Celery                              │ LangGraph Pipeline
┌───▼──────────┐  ┌────────────────▼─────────────────┐
│ Redis + Worker │  │ Router → Retriever → Validator   │
│ async ingest   │  │              → Synthesizer         │
│ progress track │  └─────────────────┬─────────────────┘
└────┬──────────┘          │ retrieve
     │ store      ┌──────────▼────────────────┐
     └──────────►│ ChromaDB + BM25 Index    │
                 │ RRF Fusion + CrossEncoder │
                 └──────────────────────────┘
```

## Features

| Feature | Implementation |
|---|---|
| **Hybrid search** | BM25 + semantic embeddings fused with Reciprocal Rank Fusion |
| **Re-ranking** | CrossEncoder `ms-marco-MiniLM-L-6-v2` reorders top-8 to top-4 |
| **Multi-agent pipeline** | LangGraph: QueryRouter → HybridRetriever → Validator → Synthesizer |
| **Conversation memory** | Redis-backed session history, injected into each prompt |
| **Async ingestion** | Celery + Redis worker with per-step progress tracking |
| **RAGAS evaluation** | faithfulness, answer\_relevancy, context\_recall, context\_precision |
| **Analytics dashboard** | Plotly charts: queries per collection, latency over time |
| **Multi-provider** | OpenAI or Google Gemini, swap via a single `.env` variable |
| **Docker ready** | `docker compose up` starts backend + worker + frontend + Redis |

## Quickstart

### Option A: Docker (recommended)

```bash
git clone https://github.com/emircabalak/DocuMind.git && cd DocuMind
cp .env.example .env          # add your API key
docker compose up --build
```

- Frontend: http://localhost:8501
- API docs: http://localhost:8000/docs

### Option B: Local

```bash
git clone
https://github.com/emircabalak/DocuMind.git && cd DocuMind
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your API key

# Terminal 1: Redis
docker run -p 6379:6379 redis:7-alpine

# Terminal 2: FastAPI backend
uvicorn app.main:app --reload

# Terminal 3: Celery worker
celery -A worker.celery_app.celery worker --loglevel=info

# Terminal 4: Streamlit frontend
streamlit run frontend/app.py
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/documents/upload` | Upload file; returns `task_id` |
| `GET` | `/api/tasks/{task_id}` | Poll async ingestion progress |
| `POST` | `/api/query` | Query collection (multi-turn) |
| `GET` | `/api/collections` | List indexed collections |
| `DELETE` | `/api/collections/{name}` | Remove collection + BM25 index |
| `DELETE` | `/api/sessions/{id}` | Clear conversation history |
| `GET` | `/api/analytics/stats` | Aggregate query stats |
| `GET` | `/api/analytics/logs` | Raw query log |
| `POST` | `/api/evaluation/run` | Run RAGAS evaluation |

## Project Structure

```
├── app/
│   ├── config.py            # Pydantic settings (single source of truth)
│   ├── ingestion/
│   │   ├── loader.py          # PDF / TXT / MD → Documents
│   │   ├── chunker.py         # RecursiveCharacterTextSplitter
│   │   └── tasks.py           # Celery async ingest task
│   ├── vectorstore/
│   │   ├── embeddings.py      # Embedding provider factory
│   │   ├── chroma.py          # ChromaDB CRUD
│   │   └── bm25.py            # BM25Okapi keyword index
│   ├── search/
│   │   ├── hybrid.py          # Reciprocal Rank Fusion
│   │   └── reranker.py        # CrossEncoder re-ranking
│   ├── memory/
│   │   └── session.py         # Redis-backed conversation history
│   ├── agents/
│   │   ├── graph.py           # LangGraph StateGraph definition
│   │   ├── router.py          # Query type classifier
│   │   ├── retriever.py       # Hybrid search + rerank node
│   │   ├── validator.py       # Context relevance check
│   │   └── synthesizer.py     # Conversation-aware answer generator
│   ├── analytics/
│   │   └── logger.py          # Redis query log (latency, collection, session)
│   ├── evaluation/
│   │   └── ragas_eval.py      # RAGAS pipeline wrapper
│   └── api/
│       ├── routes.py          # Core endpoints (upload, query, collections)
│       ├── analytics.py       # /analytics/stats and /analytics/logs
│       └── evaluation.py      # /evaluation/run
├── frontend/
│   ├── app.py               # 3-tab Streamlit app
│   └── components/
│       ├── chat.py            # Multi-turn chat UI
│       ├── uploader.py        # Async upload with progress bar
│       └── analytics_view.py  # Plotly charts
├── worker/
│   └── celery_app.py        # Celery app + broker config
├── docker-compose.yml
├── Dockerfile.backend / .worker / .frontend
├── requirements.txt
├── requirements-dev.txt     # ragas + test tools
└── .env.example
```

## Retrieval ablation (BEIR SciFact)

Does each retrieval stage earn its place? [`benchmarks/scifact_retrieval.py`](benchmarks/scifact_retrieval.py) runs the app's own BM25 tokenizer, RRF fusion and CrossEncoder reranker on SciFact (5,183 abstracts, 300 test queries). Two changes from the app: the dense model is `BAAI/bge-small-en-v1.5` run locally instead of OpenAI embeddings, and each abstract is one chunk.

Standard BEIR setting (100 results per retriever):

| Retriever | nDCG@10 | Recall@100 |
|---|---|---|
| BM25 | 0.652 | 0.873 |
| Dense (bge-small) | 0.713 | 0.942 |
| Hybrid (RRF) | 0.704 | 0.965 |
| Hybrid + rerank top 8 | 0.691 | 0.965 |
| Hybrid + rerank top 30 | 0.698 | 0.965 |

BM25 lands close to the published BEIR number (0.665), and bge-small matches its reported score, so the setup is sound.

As the app actually runs it (8 results per retriever, fused, reranked to the 4 chunks the LLM sees), Recall@4 of the final context:

| Pipeline | Recall@4 |
|---|---|
| BM25 only | 0.706 |
| Dense only | 0.725 |
| Hybrid, no rerank | 0.754 |
| Hybrid + rerank (current app) | 0.742 |

Paired over queries, with 95% bootstrap intervals:

- Hybrid beats dense alone by +0.029 [+0.000, +0.058] and BM25 alone by +0.048 [+0.014, +0.082]. Fusion helps, though the margin over dense is small.
- The reranker changes Recall@4 by -0.012 [-0.046, +0.022]. No measurable gain. `ms-marco-MiniLM-L-6-v2` was trained on web search queries, and SciFact queries are scientific claims, so this is a domain mismatch rather than proof that reranking never helps.

One dataset with one dense model, so this says nothing yet about the app's real documents. It does show the reranker should be measured on the target data before it is kept.

## Architecture Deep Dive

### Hybrid Search

Pure semantic search misses exact keyword matches; pure BM25 misses semantic similarity. This system runs both in parallel and merges results using **Reciprocal Rank Fusion (RRF)**:

```
score(doc) = Σ 1 / (rank_in_list + 60)
```

The merged top-8 candidates are then re-ranked by a `CrossEncoder` (pairwise query-document scoring). On SciFact this step did not improve the final context (see Retrieval ablation below), so whether it pays for its latency depends on the domain.

### LangGraph Agent Pipeline

```
Query
  └→ Router       classifies intent (factual / analytical / comparison / summarization)
       └→ Retriever  hybrid_search(k=8) → rerank(top_k=4)
            └→ Validator  LLM checks context relevance; short-circuits to END if irrelevant
                 └→ Synthesizer  injects conversation history + query type into prompt
```

The conditional edge in the Validator prevents hallucinated answers when the retrieved context is unrelated to the question.

### RAGAS Evaluation

Send test cases to `POST /api/evaluation/run`:

```json
{
  "collection": "my-docs",
  "test_cases": [
    {"question": "What is X?", "ground_truth": "X is ..."}
  ]
}
```

Returns `faithfulness`, `answer_relevancy`, `context_recall`, `context_precision`, standard RAG quality metrics that are reproducible and comparable across system versions.

## License

MIT
