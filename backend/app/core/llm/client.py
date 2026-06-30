from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional

from openai import OpenAI
from opentelemetry import trace
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


@dataclass(frozen=True)
class Message:
    role: str
    content: str


class LLMError(Exception):
    pass


class LLMClient:
    """Lightweight abstraction around the OpenAI Chat Completions API.

    This stays intentionally minimal and domain-agnostic. Higher-level agents build on it.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        request_timeout_seconds: int = 60,
    ) -> None:
        self._client = OpenAI(api_key=api_key, timeout=request_timeout_seconds)
        self._model = model

    @retry(
        retry=retry_if_exception_type(LLMError),
        wait=wait_exponential(multiplier=0.5, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def chat(
        self,
        messages: Iterable[Message],
        *,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        response_format: Optional[Mapping[str, Any]] = None,
        tools: Optional[List[Mapping[str, Any]]] = None,
        tool_choice: Optional[str | Mapping[str, Any]] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span("llm.chat") as span:
            span.set_attribute("llm.model", self._model)
            try:
                payload: Dict[str, Any] = {
                    "model": self._model,
                    "temperature": temperature,
                    "messages": [m.__dict__ for m in messages],
                }
                if max_tokens is not None:
                    payload["max_tokens"] = max_tokens
                if response_format is not None:
                    payload["response_format"] = response_format
                if tools is not None:
                    payload["tools"] = tools
                if tool_choice is not None:
                    payload["tool_choice"] = tool_choice
                if extra:
                    payload.update(dict(extra))

                completion = self._client.chat.completions.create(**payload)
                choice = completion.choices[0]
                content = choice.message
                result = {
                    "id": completion.id,
                    "model": completion.model,
                    "finish_reason": choice.finish_reason,
                    "message": {
                        "role": content.role,
                        "content": content.content,
                        "tool_calls": getattr(content, "tool_calls", None),
                    },
                    "usage": completion.usage.dict() if hasattr(completion.usage, "dict") else None,
                }
                if result.get("usage"):
                    usage = result["usage"]
                    span.set_attribute("llm.usage.prompt_tokens", usage.get("prompt_tokens", 0))
                    span.set_attribute(
                        "llm.usage.completion_tokens", usage.get("completion_tokens", 0)
                    )
                    span.set_attribute("llm.usage.total_tokens", usage.get("total_tokens", 0))
                span.set_attribute("llm.finish_reason", result.get("finish_reason"))
                return result
            except Exception as exc:  # noqa: BLE001
                span.record_exception(exc)
                raise LLMError(str(exc)) from exc
