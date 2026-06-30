from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer, PromptSpec


@dataclass(frozen=True)
class QueryAnalysis:
    intent: str
    entities: Dict[str, List[str]]
    complexity: float
    domain: str
    reasoning: str


class QueryAnalyzer:
    """Analyzes user queries to extract intent, entities, complexity, and domain.

    This implementation uses the prompt asset at prompts/agents/query_analyzer/v1.yaml.
    """

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def analyze(
        self,
        query: str,
        collections: List[str],
        session_context: Optional[Dict[str, Any]] = None,
    ) -> QueryAnalysis:
        spec = self._renderer.load("agents", "query_analyzer", "v1")
        context = {
            "query": query,
            "collections": collections,
            "session_context": session_context or {},
        }
        rendered = self._renderer.render(spec, context)

        messages = [
            Message(role="system", content=rendered.system),
            Message(role="user", content=rendered.user),
        ]

        response = self._llm.chat(
            messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )

        content = response["message"]["content"]
        try:
            data = json.loads(content)
            return QueryAnalysis(
                intent=data["intent"],
                entities=data["entities"],
                complexity=float(data["complexity"]),
                domain=data["domain"],
                reasoning=data["reasoning"],
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ValueError(f"Failed to parse query analysis: {exc}") from exc
