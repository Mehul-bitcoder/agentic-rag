from __future__ import annotations

from prometheus_client import Counter, Histogram


REQUEST_LATENCY = Histogram(
    "http_request_latency_seconds",
    "HTTP request latency",
    labelnames=("path", "method", "status"),
)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    labelnames=("path", "method", "status"),
)

LLM_TOKENS = Counter(
    "llm_tokens_total",
    "Total tokens used by LLM",
    labelnames=("model", "type"),  # type: prompt|completion
)
