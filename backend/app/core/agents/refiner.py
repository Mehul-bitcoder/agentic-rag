from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class RefinedAnswer:
  refined_answer: str
  improvements_applied: List[str]
  refinement_reasoning: str


class ResponseRefiner:
  """Improves the answer based on evaluator feedback while preserving grounding."""

  def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
    self._llm = llm_client
    self._renderer = prompt_renderer

  def refine(
    self,
    *,
    answer: str,
    evaluation: Dict[str, Any],
    context: str,
    query: str,
  ) -> RefinedAnswer:
    spec = self._renderer.load("agents", "refiner", "v1")
    ctx = {
      "answer": answer,
      "evaluation": evaluation,
      "context": context,
      "query": query,
    }
    rendered = self._renderer.render(spec, ctx)

    messages = [
      Message(role="system", content=rendered.system),
      Message(role="user", content=rendered.user),
    ]
    resp = self._llm.chat(messages, temperature=0.3, response_format={"type": "json_object"})
    content = resp["message"]["content"]
    try:
      data = json.loads(content)
      return RefinedAnswer(
        refined_answer=str(data.get("refined_answer", "")),
        improvements_applied=[str(x) for x in data.get("improvements_applied", [])],
        refinement_reasoning=str(data.get("refinement_reasoning", "")),
      )
    except (json.JSONDecodeError, KeyError, ValueError) as exc:
      raise ValueError(f"Failed to parse refined answer: {exc}") from exc


