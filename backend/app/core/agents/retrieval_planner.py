from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class RetrievalPlan:
    collection: str
    methods: List[str]
    parameters: Dict[str, Any]
    filters: Dict[str, Any]
    sort: Optional[str]
    reasoning: str


class RetrievalPlanner:
    """Plans optimal retrieval strategies based on query analysis.

    This implementation uses the prompt asset at prompts/agents/retrieval_planner/v1.yaml.
    """

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def plan(
        self,
        query_analysis: Any,
        collections: List[str],
        collection_capabilities: Dict[str, Any],
        default_params: Dict[str, Any],
    ) -> RetrievalPlan:
        spec = self._renderer.load("agents", "retrieval_planner", "v1")
        context = {
            "query_analysis": json.dumps(getattr(query_analysis, "__dict__", query_analysis)),
            "collections": collections,
            "collection_capabilities": collection_capabilities,
            "default_params": default_params,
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
            return RetrievalPlan(
                collection=data["collection"],
                methods=data["methods"],
                parameters=data["parameters"],
                filters=data["filters"],
                sort=data.get("sort"),
                reasoning=data["reasoning"],
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ValueError(f"Failed to parse retrieval plan: {exc}") from exc
