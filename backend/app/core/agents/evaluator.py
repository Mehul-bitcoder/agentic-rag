from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class Evaluation:
    grounding_score: float
    coverage_score: float
    citation_quality: float
    action: str
    improvement_notes: List[str]
    reasoning: str


class ResponseEvaluator:
    """Grades the generated answer and decides accept/refine action."""

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def evaluate(
        self,
        *,
        answer: str,
        context: str,
        query: str,
        blogs: List[Dict[str, Any]],
        products: List[Dict[str, Any]],
    ) -> Evaluation:
        spec = self._renderer.load("agents", "evaluator", "v1")
        ctx = {
            "answer": answer,
            "context": context,
            "query": query,
            "blogs": blogs,
            "products": products,
        }
        rendered = self._renderer.render(spec, ctx)

        messages = [
            Message(role="system", content=rendered.system),
            Message(role="user", content=rendered.user),
        ]
        resp = self._llm.chat(messages, temperature=0.1, response_format={"type": "json_object"})
        content = resp["message"]["content"]
        try:
            data = json.loads(content)
            return Evaluation(
                grounding_score=float(data.get("grounding_score", 0.0)),
                coverage_score=float(data.get("coverage_score", 0.0)),
                citation_quality=float(data.get("citation_quality", 0.0)),
                action=str(data.get("action", "accept")),
                improvement_notes=[str(x) for x in data.get("improvement_notes", [])],
                reasoning=str(data.get("reasoning", "")),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            # If JSON parsing fails, return default evaluation to avoid breaking the flow
            print(f"Warning: Failed to parse evaluation JSON: {exc}")
            print(f"Raw content: {content}")
            return Evaluation(
                grounding_score=0.8,  # Default good score
                coverage_score=0.8,   # Default good score
                citation_quality=0.8, # Default good score
                action="accept",     # Default accept
                improvement_notes=[],
                reasoning="Evaluation parsing failed, using defaults",
            )
