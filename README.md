# RAG Document Assistant

A production-ready Retrieval-Augmented Generation (RAG) system that lets you upload documents (PDF, TXT, Markdown) and query them with natural language. Built with LangChain, ChromaDB, FastAPI, and Streamlit.

## Architecture

```
┌──────────────────────────────────────────────────┐
│               Streamlit Frontend                 │
│   Upload Docs │ Chat Interface │ Source Viewer   │
└────────────────────┬─────────────────────────────┘
                     │ HTTP REST
┌────────────────────▼─────────────────────────────┐
│                FastAPI Backend                   │
│  POST /documents/upload                          │
│  POST /query                                     │
│  GET  /collections                               │
│  DELETE /collections/{name}                      │
└──────┬──────────────────────────┬────────────────┘
       │                          │
┌──────▼──────────┐    ┌──────────▼──────────────┐
│   Ingestion     │    │      RAG Chain           │
│  PyPDF2         │    │  LangChain RetrievalQA   │
│  RecursiveText  │    │  GPT-4o-mini / Gemini    │
│  Splitter       │    │  Flash                   │
└──────┬──────────┘    └──────────┬───────────────┘
       │ embed                    │ retrieve
┌──────▼──────────────────────────▼───────────────┐
│                 ChromaDB                        │
│          Persistent Vector Store                │
│  OpenAI text-embedding-3-small │ Gemini Embed   │
└─────────────────────────────────────────────────┘
```

## Features

- **Multi-format ingestion** — PDF, TXT, and Markdown files
- **Provider flexibility** — Switch between OpenAI and Google Gemini via a single `.env` variable
- **Source citations** — Every answer includes the source document, page number, and a text excerpt
- **Collection management** — Organize documents into named collections; add or delete via UI or API
- **Persistent storage** — ChromaDB persists embeddings to disk; no re-indexing on restart
- **Interactive API docs** — FastAPI auto-generates Swagger UI at `/docs`

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend API | FastAPI + Uvicorn |
| RAG Orchestration | LangChain |
| Vector Database | ChromaDB |
| Embeddings | OpenAI `text-embedding-3-small` / Google `embedding-001` |
| LLM | OpenAI `gpt-4o-mini` / Google `gemini-2.0-flash` |
| Document Parsing | PyPDF2 (PDF), pathlib (TXT / MD) |
| Text Chunking | LangChain `RecursiveCharacterTextSplitter` |

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/emircabalak/Claude.git
cd Claude
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Open .env and add your API key
```

### 3. Start the backend

```bash
uvicorn app.main:app --reload
# Swagger UI → http://localhost:8000/docs
```

### 4. Start the frontend (new terminal)

```bash
streamlit run frontend/app.py
# Opens at http://localhost:8501
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/documents/upload` | Upload and index a document (`multipart/form-data`) |
| `POST` | `/api/query` | Query a collection (`{collection, question}` JSON) |
| `GET` | `/api/collections` | List all indexed collections |
| `DELETE` | `/api/collections/{name}` | Delete a collection and its vectors |

### Example — query via curl

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"collection": "my-docs", "question": "What is the main topic?"}'
```

## Project Structure

```
├── app/
│   ├── main.py               # FastAPI app + CORS + env loading
│   ├── ingestion/
│   │   ├── loader.py         # PDF / TXT / MD → LangChain Documents
│   │   └── chunker.py        # RecursiveCharacterTextSplitter wrapper
│   ├── vectorstore/
│   │   ├── embeddings.py     # Embedding provider factory
│   │   └── chroma.py         # ChromaDB add / search / list / delete
│   ├── rag/
│   │   └── chain.py          # LLM factory + RetrievalQA chain builder
│   └── api/
│       └── routes.py         # FastAPI route handlers + Pydantic models
├── frontend/
│   └── app.py                # Streamlit chat UI
├── .env.example              # Environment variable template
├── requirements.txt
└── README.md
```

## Why RAG?

Standard LLMs have a knowledge cutoff and no access to private documents. RAG closes this gap:

1. **Chunk** — Split documents into overlapping 1 000-character segments (200-char overlap preserves cross-boundary context)
2. **Embed** — Convert each chunk to a high-dimensional vector capturing semantic meaning
3. **Retrieve** — At query time, embed the question and fetch the top-4 most similar chunks
4. **Augment** — Inject retrieved chunks into the LLM prompt as grounding context

This avoids the cost of fine-tuning while enabling accurate, source-grounded answers over any private document collection.

## License

MIT
