from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class AssembledContext:
    context: str
    citations: List[Dict[str, Any]]
    selected_chunk_ids: List[str]
    reasoning: str
    estimated_tokens: int
    unique_sources: int


class ContextAssembler:
    """Curates retrieved chunks into an optimal context window with citations."""

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def assemble(
        self,
        *,
        retrieved_chunks: List[Dict[str, Any]],
        query: str,
        max_tokens: int = 4000,
    ) -> AssembledContext:
        spec = self._renderer.load("agents", "context_assembler", "v1")
        context = {
            "retrieved_chunks": retrieved_chunks,
            "query": query,
            "max_tokens": max_tokens,
        }
        rendered = self._renderer.render(spec, context)

        messages = [
            Message(role="system", content=rendered.system),
            Message(role="user", content=rendered.user),
        ]
        resp = self._llm.chat(messages, temperature=0.2, response_format={"type": "json_object"})
        content = resp["message"]["content"]
        try:
            data = json.loads(content)
            return AssembledContext(
                context=str(data.get("context", "")),
                citations=list(data.get("citations", [])),
                selected_chunk_ids=[str(x) for x in data.get("selected_chunk_ids", [])],
                reasoning=str(data.get("reasoning", "")),
                estimated_tokens=int(data.get("estimated_tokens", 0)),
                unique_sources=int(data.get("unique_sources", 0)),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ValueError(f"Failed to parse assembled context: {exc}") from exc
