from __future__ import annotations

from functools import lru_cache
from typing import Optional

from app.retrieval.bge_reranker import BGEReranker


@lru_cache(maxsize=1)
def get_bge_reranker(backend: Optional[str] = "onnx") -> BGEReranker:
    """Return a process-wide singleton instance of the BGE reranker.

    The backend defaults to ONNX for fast, offline inference. Subsequent calls
    ignore different backend arguments due to caching, ensuring a single instance.
    """
    return BGEReranker(backend=backend)


def warmup_reranker() -> bool:
    """Attempt to initialize the reranker singleton, returning True on success."""
    try:
        _ = get_bge_reranker()
        return True
    except Exception:
        return False
