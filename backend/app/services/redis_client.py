from __future__ import annotations

from functools import lru_cache
from typing import Optional

from redis.asyncio import Redis

from app.config import get_settings


@lru_cache(maxsize=1)
def get_redis(url_override: Optional[str] = None) -> Redis:
    settings = get_settings()
    url = url_override or settings.redis.url
    # decode_responses=True ensures we work with str for keys/values
    return Redis.from_url(url, decode_responses=True)
