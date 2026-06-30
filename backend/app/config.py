from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from dotenv import dotenv_values
from pydantic import BaseModel, Field, ValidationError


class OpenAISettings(BaseModel):
    api_key: Optional[str] = None
    model: str = Field(default="gpt-4o-mini")
    timeout_seconds: int = Field(default=60, ge=1, le=300)


class QdrantSettings(BaseModel):
    # Accept plain strings so we can support custom schemes like embedded://
    url: str
    api_key: Optional[str] = None


class RedisSettings(BaseModel):
    url: str = Field(default="redis://localhost:6379/0")


class ObservabilitySettings(BaseModel):
    otel_exporter_otlp_endpoint: Optional[str] = None
    prometheus_enabled: bool = True


class RerankerSettings(BaseModel):
    backend: Optional[str] = None
    onnx_path: Optional[str] = None
    model: Optional[str] = None


class RetrievalDefaults(BaseModel):
    max_k: int = Field(default=50, ge=1, le=500)
    default_k: int = Field(default=20, ge=1)
    source_diversity_min: int = Field(default=3, ge=1)
    grounding_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    coverage_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    complexity_low_cutoff: float = Field(default=0.45, ge=0.0, le=1.0)
    complexity_high_cutoff: float = Field(default=0.75, ge=0.0, le=1.0)


class AppSettings(BaseModel):
    environment: str = Field(default="dev")
    service_name: str = Field(default="agentic-rag-backend")
    log_level: str = Field(default="INFO")
    domain: str = Field(default="home_decor")

    openai: OpenAISettings
    qdrant: QdrantSettings
    redis: RedisSettings = Field(default_factory=RedisSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    retrieval: RetrievalDefaults = Field(default_factory=RetrievalDefaults)

    class Config:
        frozen = True


def _to_bool(value: str, default: bool) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _env_path(default_filename: str = ".env") -> str:
    # default to backend/.env alongside this module's parent directory
    backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    return os.path.join(backend_dir, default_filename)


def _load_from_env_file(env_file: Optional[str] = None) -> AppSettings:
    path = env_file or _env_path()
    # Strictly read from the .env file only (no OS env merge)
    env = dotenv_values(path)
    # Fail fast if .env is missing or empty
    if not env or len(env.keys()) == 0:
        raise RuntimeError(
            f"No environment variables found; ensure .env exists at: {path} or set required vars in the environment"
        )

    def must_get(name: str) -> str:
        value = env.get(name)
        if not value:
            raise RuntimeError(f"Missing required env var in {path}: {name}")
        return str(value)

    try:
        settings = AppSettings(
            environment=str(env.get("ENVIRONMENT", "dev")),
            service_name=str(env.get("SERVICE_NAME", "agentic-rag-backend")),
            log_level=str(env.get("LOG_LEVEL", "INFO")),
            domain=str(env.get("DOMAIN", "home_decor")),
            openai=OpenAISettings(
                api_key=(str(env.get("OPENAI_API_KEY")) if env.get("OPENAI_API_KEY") else None),
                model=str(env.get("OPENAI_MODEL", "gpt-4o-mini")),
                timeout_seconds=int(str(env.get("OPENAI_TIMEOUT_SECONDS", "60"))),
            ),
            qdrant=QdrantSettings(
                url=str(env.get("QDRANT_URL", "http://localhost:6333")),
                api_key=(str(env.get("QDRANT_API_KEY")) if env.get("QDRANT_API_KEY") else None),
            ),
            redis=RedisSettings(url=str(env.get("REDIS_URL", "redis://localhost:6379/0"))),
            observability=ObservabilitySettings(
                otel_exporter_otlp_endpoint=(
                    str(env.get("OTEL_EXPORTER_OTLP_ENDPOINT"))
                    if env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
                    else None
                ),
                prometheus_enabled=_to_bool(str(env.get("PROMETHEUS_ENABLED", "true")), True),
            ),
            reranker=RerankerSettings(
                backend=(
                    str(env.get("BGE_RERANKER_BACKEND"))
                    if env.get("BGE_RERANKER_BACKEND")
                    else None
                ),
                onnx_path=str(env.get("BGE_ONNX_PATH")) if env.get("BGE_ONNX_PATH") else None,
                model=str(env.get("BGE_RERANKER_MODEL")) if env.get("BGE_RERANKER_MODEL") else None,
            ),
            retrieval=RetrievalDefaults(
                max_k=int(str(env.get("RETRIEVAL_MAX_K", "50"))),
                default_k=int(str(env.get("RETRIEVAL_DEFAULT_K", "20"))),
                source_diversity_min=int(str(env.get("SOURCE_DIVERSITY_MIN", "3"))),
                grounding_threshold=float(str(env.get("GROUNDING_THRESHOLD", "0.8"))),
                coverage_threshold=float(str(env.get("COVERAGE_THRESHOLD", "0.75"))),
                complexity_low_cutoff=float(str(env.get("COMPLEXITY_LOW_CUTOFF", "0.45"))),
                complexity_high_cutoff=float(str(env.get("COMPLEXITY_HIGH_CUTOFF", "0.75"))),
            ),
        )
        return settings
    except (ValidationError, ValueError) as exc:
        raise RuntimeError(f"Configuration validation error: {exc}") from exc


@lru_cache(maxsize=1)
def get_settings(env_file: Optional[str] = None) -> AppSettings:
    return _load_from_env_file(env_file)
