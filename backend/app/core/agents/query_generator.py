from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class QueryGeneration:
    primary_query: str
    broad_queries: List[str]
    specific_queries: List[str]
    related_queries: List[str]
    reasoning: str


class QueryGenerator:
    """Generates optimized retrieval queries covering multiple aspects of intent.

    Uses domain-scoped prompt: prompts/query_generator.yaml (flat per-domain file).
    """

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def generate(self, *, query: str, analyzed_query: Dict[str, Any]) -> QueryGeneration:
        spec = self._renderer.load("agents", "query_generator", "v1")
        context = {"query": query, "analyzed_query": analyzed_query}
        rendered = self._renderer.render(spec, context)

        messages = [
            Message(role="system", content=rendered.system),
            Message(role="user", content=rendered.user),
        ]
        response = self._llm.chat(
            messages, temperature=0.2, response_format={"type": "json_object"}
        )
        content = response["message"]["content"]
        try:
            data = json.loads(content)
            return QueryGeneration(
                primary_query=str(data["primary_query"]).strip(),
                broad_queries=[str(x) for x in data.get("broad_queries", [])],
                specific_queries=[str(x) for x in data.get("specific_queries", [])],
                related_queries=[str(x) for x in data.get("related_queries", [])],
                reasoning=str(data.get("reasoning", "")),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ValueError(f"Failed to parse query generation: {exc}") from exc
