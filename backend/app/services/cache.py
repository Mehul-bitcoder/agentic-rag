from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Optional

from app.services.redis_client import get_redis


@dataclass
class CacheResult:
    value: Optional[str]
    hit: bool


class Cache:
    def __init__(self, namespace: str = "cache") -> None:
        self._ns = namespace

    def _key(self, key: str) -> str:
        return f"{self._ns}:{key}"

    async def get(self, key: str) -> CacheResult:
        redis = get_redis()
        raw = await redis.get(self._key(key))
        return CacheResult(value=raw, hit=raw is not None)

    async def set(self, key: str, value: str, ttl_seconds: Optional[int] = None) -> None:
        redis = get_redis()
        await redis.set(self._key(key), value, ex=ttl_seconds)

    async def get_json(self, key: str) -> CacheResult:
        result = await self.get(key)
        if not result.hit:
            return result
        try:
            value = json.loads(result.value or "null")
            return CacheResult(value=value, hit=True)  # type: ignore[return-value]
        except json.JSONDecodeError:
            return CacheResult(value=None, hit=False)

    async def set_json(self, key: str, obj: Any, ttl_seconds: Optional[int] = None) -> None:
        await self.set(key, json.dumps(obj, separators=(",", ":")), ttl_seconds)
