from __future__ import annotations

# Core package aggregate exports for backwards compatibility during migration

# LLM
from .llm import LLMClient, Message, LLMError  # noqa: F401
from .llm import PromptRenderer, PromptSpec, PromptNotFoundError  # noqa: F401

# Observability
from .observability.logger import configure_logging  # noqa: F401
from .observability.metrics import REQUEST_COUNT, REQUEST_LATENCY, LLM_TOKENS  # noqa: F401
from .observability.tracer import setup_tracing, instrument_fastapi, instrument_redis  # noqa: F401

__all__ = [
    # LLM
    "LLMClient",
    "Message",
    "LLMError",
    "PromptRenderer",
    "PromptSpec",
    "PromptNotFoundError",
    # Observability
    "configure_logging",
    "REQUEST_COUNT",
    "REQUEST_LATENCY",
    "LLM_TOKENS",
    "setup_tracing",
    "instrument_fastapi",
    "instrument_redis",
]
