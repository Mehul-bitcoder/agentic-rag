from __future__ import annotations

import os
import sys
import json
from typing import Any, Dict, Iterable, Optional

import pytest

# Ensure project root (backend) is on sys.path when running with `python tests/...`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.llm import PromptRenderer
from app.core.agents import AgentInterface, OrchestratorOptions


class ScriptedLLM:
    """Returns canned JSON per last system message hint to simulate each agent."""

    def chat(
        self,
        messages: Iterable[Dict[str, Any]],
        *,
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # Support both dict messages and dataclass objects with .role/.content
        def _sys_content(msgs):
            for m in msgs:
                role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
                if role == "system":
                    return m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
            return ""

        content = _sys_content(messages)
        if "Query Analyzer" in content:
            payload = {
                "intent": "MIXED",
                "entities": {
                    "products": [],
                    "brands": [],
                    "categories": ["bedroom"],
                    "attributes": ["modern"],
                    "concepts": [],
                },
                "complexity": 0.8,
                "domain": "mixed",
                "reasoning": "complex",
            }
        elif "Smart Query Generator" in content or "Generate 4-6 retrieval queries" in content:
            payload = {
                "primary_query": "modern bedroom design ideas",
                "broad_queries": ["bedroom ideas"],
                "specific_queries": ["teenage bedroom ideas"],
                "related_queries": ["bedroom makeover"],
                "reasoning": "coverage",
            }
        elif "Task Orchestrator" in content:
            payload = {
                "steps": [
                    {
                        "tool": "blog_retriever",
                        "purpose": "tips",
                        "inputs": {},
                        "needs_context": False,
                    }
                ],
                "parallelizable": True,
                "reasoning": "independent",
            }
        elif "Retrieval Planner" in content:
            payload = {
                "collection": "blog_chunks_v3",
                "methods": ["hybrid"],
                "parameters": {
                    "k": 10,
                    "alpha": 0.6,
                    "rerank_k": 0,
                    "mmr": False,
                    "mmr_lambda": 0.7,
                    "mqe_variants": 4,
                },
                "filters": {},
                "sort": None,
                "reasoning": "hybrid best",
            }
        elif "Context Assembler" in content:
            payload = {
                "context": "[1] content",
                "citations": [{"id": "1", "source": "A", "title": "X"}],
                "selected_chunk_ids": ["1"],
                "reasoning": "balanced",
                "estimated_tokens": 100,
                "unique_sources": 1,
            }
        elif "LLM Generator" in content or "Produce a grounded answer" in content:
            payload = {"answer": "Answer [1]", "inline_citations": ["1"], "grounding_warnings": []}
        elif "Response Evaluator" in content:
            payload = {
                "grounding_score": 0.9,
                "coverage_score": 0.85,
                "citation_quality": 0.9,
                "action": "accept",
                "improvement_notes": [],
                "reasoning": "good",
            }
        else:
            payload = {}
        return {
            "id": "mock",
            "model": "mock",
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps(payload), "tool_calls": None},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


@pytest.fixture
def renderer() -> PromptRenderer:
    return PromptRenderer(domain="home_decor")


def test_orchestrator_quality_path(renderer: PromptRenderer) -> None:
    ai = AgentInterface(llm_client=ScriptedLLM(), prompt_renderer=renderer)
    out = ai.run(
        user_query="complex mixed query",
        conversation_history=[],
        options=OrchestratorOptions(force_quality_path=True),
    )
    assert out["diagnostics"]["path_taken"] == "quality"
    assert "answer" in out and out["citations"]


def test_orchestrator_fast_path(renderer: PromptRenderer) -> None:
    class LowComplexityLLM(ScriptedLLM):
        def chat(self, messages, **kwargs):
            def _sys_content(msgs):
                for m in msgs:
                    role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
                    if role == "system":
                        return (
                            m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
                        )
                return ""

            scontent = _sys_content(messages)
            if "Query Analyzer" in scontent:
                payload = {
                    "intent": "informational",
                    "entities": {},
                    "complexity": 0.2,
                    "domain": "blogs",
                    "reasoning": "simple",
                }
                return {
                    "id": "mock",
                    "model": "mock",
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(payload),
                        "tool_calls": None,
                    },
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }
            return super().chat(messages, **kwargs)

    ai = AgentInterface(llm_client=LowComplexityLLM(), prompt_renderer=renderer)
    out = ai.run(
        user_query="simple query",
        conversation_history=[],
        options=OrchestratorOptions(force_quality_path=False),
    )
    assert out["diagnostics"]["path_taken"] == "fast"


if __name__ == "__main__":
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__]))
