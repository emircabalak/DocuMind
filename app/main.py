import contextlib

from dotenv import load_dotenv

load_dotenv()

from app.config import settings  # noqa: E402

# Register Celery app so task dispatch works from within FastAPI
import worker.celery_app  # noqa: E402, F401

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from app.api import analytics, evaluation, routes  # noqa: E402


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.openai_api_key and not settings.google_api_key:
        print("WARNING: No LLM API key configured. Set OPENAI_API_KEY or GOOGLE_API_KEY in .env")
    yield


app = FastAPI(
    title="DocuMind Pro — RAG Platform",
    description=(
        "Production-grade RAG with hybrid search, LangGraph multi-agent pipeline, "
        "conversation memory, RAGAS evaluation, and analytics."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")
app.include_router(evaluation.router, prefix="/api")
