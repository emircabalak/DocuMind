import json
from typing import Dict, List

from app.config import settings

_redis_client = None


def _get_redis():
    global _redis_client
    if _redis_client is None:
        import redis
        _redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    return _redis_client


def get_history(session_id: str) -> List[Dict]:
    if not session_id:
        return []
    try:
        raw = _get_redis().get(f"session:{session_id}")
        return json.loads(raw) if raw else []
    except Exception:
        return []


def add_turn(session_id: str, human: str, ai: str) -> None:
    if not session_id:
        return
    try:
        r = _get_redis()
        history = get_history(session_id)
        history.append({"human": human, "ai": ai})
        r.setex(
            f"session:{session_id}",
            settings.session_ttl_seconds,
            json.dumps(history),
        )
    except Exception:
        pass


def clear_session(session_id: str) -> None:
    try:
        _get_redis().delete(f"session:{session_id}")
    except Exception:
        pass


def format_history_for_prompt(history: List[Dict], max_turns: int = 5) -> str:
    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        lines.append(f"Human: {turn['human']}")
        lines.append(f"Assistant: {turn['ai']}")
    return "\n".join(lines)
