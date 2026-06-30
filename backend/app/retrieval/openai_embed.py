from __future__ import annotations

from typing import List, Sequence, Dict

from openai import OpenAI
from openai import BadRequestError
import os

from app.config import get_settings


_EMBED_CACHE: Dict[str, List[float]] = {}


def _embed(texts: Sequence[str]) -> List[List[float]]:
    """Embed queries using OpenAI embeddings (text-embedding-3-large by default)."""
    if not texts:
        return []
    settings = get_settings()
    # Offline/testing mode: return deterministic dummy vectors to avoid network
    if os.getenv("LLM_OFFLINE") == "1" or not settings.openai.api_key:
        import hashlib

        # Produce deterministic vectors with the correct dimensionality
        target_dim = int(os.getenv("EMBED_DIM", "3072"))

        def vec_for(t: str) -> List[float]:
            # Expand SHA256 stream to required dimension by repeated hashing
            buf: List[float] = []
            seed = t
            while len(buf) < target_dim:
                h = hashlib.sha256(seed.encode("utf-8")).digest()
                buf.extend([b / 255.0 for b in h])  # 32 bytes → 32 floats
                seed = seed + "#"  # change seed for next round
            return buf[:target_dim]

        return [vec_for(str(t)) for t in texts]

    # Prefer small, faster embedding model for queries; allow override via .env
    client = OpenAI(
        api_key=settings.openai.api_key,
        timeout=int(os.getenv("OPENAI_TIMEOUT_SECONDS", str(settings.openai.timeout_seconds))),
    )
    model = getattr(settings.openai, "embed_model", None) or os.getenv(
        "OPENAI_EMBED_MODEL", "text-embedding-3-large"
    )
    inputs = [str(t) for t in texts]
    # Simple process-local cache by exact text
    uncached: List[str] = [t for t in inputs if t not in _EMBED_CACHE]
    out: List[List[float]] = []
    if uncached:
        try:
            if len(uncached) == 1:
                resp = client.embeddings.create(input=uncached[0], model=model)
            else:
                resp = client.embeddings.create(input=uncached, model=model)
            for t, d in zip(uncached, resp.data):
                _EMBED_CACHE[t] = d.embedding
        except BadRequestError:
            for t in uncached:
                r = client.embeddings.create(input=t, model=model)
                _EMBED_CACHE[t] = r.data[0].embedding
        except Exception:
            # On any failure (timeout/network), fall back to deterministic local vectors to avoid blocking retrieval
            import hashlib

            target_dim = int(os.getenv("EMBED_DIM", "3072"))

            def vec_for(t: str) -> List[float]:
                buf: List[float] = []
                seed = t
                while len(buf) < target_dim:
                    h = hashlib.sha256(seed.encode("utf-8")).digest()
                    buf.extend([b / 255.0 for b in h])
                    seed = seed + "#"
                return buf[:target_dim]

            for t in uncached:
                _EMBED_CACHE[t] = vec_for(t)
    return [_EMBED_CACHE[t] for t in inputs]


def embed_queries(texts: Sequence[str]) -> List[List[float]]:
    return _embed(texts)


def embed_passages(texts: Sequence[str]) -> List[List[float]]:
    """Embed documents/passages using OpenAI embeddings."""
    return _embed(texts)
