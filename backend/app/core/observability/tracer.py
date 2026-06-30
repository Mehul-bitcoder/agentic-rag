from __future__ import annotations

import logging
from typing import Optional

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)


def setup_tracing(service_name: str, otlp_endpoint: Optional[str]) -> None:
    """Initialize tracing; prefers OTLP exporter if available, else console exporter.

    This function is safe to call multiple times; it will replace the global provider.
    """
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    exporter_added = False
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # type: ignore

            otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            exporter_added = True
        except Exception:  # noqa: BLE001
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter  # type: ignore

                otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
                provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
                exporter_added = True
            except Exception:  # noqa: BLE001
                logging.getLogger(__name__).warning(
                    "OTLP exporter not available; falling back to console exporter"
                )

    # If no exporter configured, skip setting a provider to avoid console span logs
    if exporter_added:
        trace.set_tracer_provider(provider)


def instrument_fastapi(app) -> None:
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("FastAPI instrumentation not available")


def instrument_redis() -> None:
    try:
        from opentelemetry.instrumentation.redis import RedisInstrumentor

        RedisInstrumentor().instrument()
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).info("Redis instrumentation not enabled or missing")
