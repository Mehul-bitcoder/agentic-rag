from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class TaskStep:
    tool: str
    purpose: str
    inputs: Dict[str, Any]
    needs_context: bool


@dataclass(frozen=True)
class TaskPlan:
    steps: List[TaskStep]
    parallelizable: bool
    reasoning: str


class TaskOrchestrator:
    """Plans workflow execution (tool selection, ordering, parallelization)."""

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def plan(self, *, analyzed_query: Dict[str, Any], available_tools: Dict[str, Any]) -> TaskPlan:
        spec = self._renderer.load("agents", "task_orchestrator", "v1")
        context = {"analyzed_query": analyzed_query, "available_tools": available_tools}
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
            steps_raw = data.get("steps", [])
            steps = [
                TaskStep(
                    tool=str(s.get("tool")),
                    purpose=str(s.get("purpose", "")),
                    inputs=dict(s.get("inputs", {})),
                    needs_context=bool(s.get("needs_context", False)),
                )
                for s in steps_raw
            ]
            return TaskPlan(
                steps=steps,
                parallelizable=bool(data.get("parallelizable", False)),
                reasoning=str(data.get("reasoning", "")),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ValueError(f"Failed to parse task plan: {exc}") from exc
