from fastapi import APIRouter

from app.analytics.logger import get_avg_latency, get_collection_stats, get_query_logs

router = APIRouter(prefix="/analytics")


@router.get("/logs")
async def query_logs(limit: int = 100):
    return {"logs": get_query_logs(limit)}


@router.get("/stats")
async def stats():
    return {
        "total_queries": len(get_query_logs(1000)),
        "avg_latency_ms": get_avg_latency(),
        "collections": get_collection_stats(),
    }
