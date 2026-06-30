from __future__ import annotations

import json
from typing import Any, Dict, Optional

from app.services.redis_client import get_redis


class SessionStore:
    """JSON session store using Redis hash per session.

    Keys:
      session:{session_id} -> Redis Hash with fields representing session attributes
    """

    def __init__(self, namespace: str = "session") -> None:
        self._ns = namespace

    def _key(self, session_id: str) -> str:
        return f"{self._ns}:{session_id}"

    async def read(self, session_id: str) -> Dict[str, Any]:
        redis = get_redis()
        data = await redis.hgetall(self._key(session_id))
        if not data:
            return {}
        decoded: Dict[str, Any] = {}
        for k, v in data.items():
            try:
                decoded[k] = json.loads(v)
            except Exception:
                decoded[k] = v
        return decoded

    async def write(self, session_id: str, state: Dict[str, Any]) -> None:
        redis = get_redis()
        encoded = {k: json.dumps(v, separators=(",", ":")) for k, v in state.items()}
        if encoded:
            await redis.hset(self._key(session_id), mapping=encoded)

    async def update_field(self, session_id: str, field: str, value: Any) -> None:
        redis = get_redis()
        await redis.hset(self._key(session_id), field, json.dumps(value, separators=(",", ":")))

    async def clear(self, session_id: str) -> None:
        redis = get_redis()
        await redis.delete(self._key(session_id))
