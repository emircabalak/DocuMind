import json
import time
from typing import Dict, List, Optional

from app.config import settings

_redis_client = None


def _get_redis():
    global _redis_client
    if _redis_client is None:
        import redis
        _redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    return _redis_client


def log_query(
    collection: str,
    question: str,
    answer_length: int,
    latency_ms: float,
    session_id: Optional[str] = None,
) -> None:
    try:
        r = _get_redis()
        entry = {
            "ts": time.time(),
            "collection": collection,
            "question": question[:120],
            "answer_len": answer_length,
            "latency_ms": round(latency_ms, 2),
            "session_id": session_id,
        }
        r.lpush("query_log", json.dumps(entry))
        r.ltrim("query_log", 0, 999)
    except Exception:
        pass


def get_query_logs(limit: int = 100) -> List[Dict]:
    try:
        raw = _get_redis().lrange("query_log", 0, limit - 1)
        return [json.loads(entry) for entry in raw]
    except Exception:
        return []


def get_collection_stats() -> Dict[str, int]:
    stats: Dict[str, int] = {}
    for entry in get_query_logs(1000):
        col = entry.get("collection", "unknown")
        stats[col] = stats.get(col, 0) + 1
    return stats


def get_avg_latency() -> float:
    logs = get_query_logs(1000)
    if not logs:
        return 0.0
    return round(sum(e.get("latency_ms", 0) for e in logs) / len(logs), 2)
