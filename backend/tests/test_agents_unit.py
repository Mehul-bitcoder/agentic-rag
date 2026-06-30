from __future__ import annotations

import os
import sys
import json
from typing import Any, Dict, Iterable, Optional

import pytest

# Ensure project root (backend) is on sys.path when running with `python tests/...`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.llm import PromptRenderer
from app.core.agents import (
    QueryAnalyzer,
    QueryGenerator,
    TaskOrchestrator,
    RetrievalPlanner,
    ContextAssembler,
    LLMGenerator,
    ResponseEvaluator,
    ResponseRefiner,
)


class MockLLMClient:
    def __init__(self, responder) -> None:
        self._responder = responder

    def chat(
        self,
        messages: Iterable[Dict[str, Any]],
        *,
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        content = self._responder(messages)
        return {
            "id": "mock",
            "model": "mock",
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": content, "tool_calls": None},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


@pytest.fixture
def renderer() -> PromptRenderer:
    return PromptRenderer(domain="home_decor")


def test_query_analyzer(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "intent": "informational",
            "entities": {
                "products": [],
                "brands": [],
                "categories": ["bedroom"],
                "attributes": ["modern"],
                "concepts": [],
            },
            "complexity": 0.3,
            "domain": "blogs",
            "reasoning": "simple advice",
        }
        return json.dumps(data)

    from app.core.agents import QueryAnalyzer

    analyzer = QueryAnalyzer(MockLLMClient(responder), renderer)
    out = analyzer.analyze("modern bedroom ideas", ["blog_chunks_v3"], {})
    assert out.intent == "informational"
    assert out.complexity == pytest.approx(0.3)


def test_query_generator(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "primary_query": "modern bedroom design ideas",
            "broad_queries": ["bedroom ideas"],
            "specific_queries": ["teenage bedroom ideas"],
            "related_queries": ["bedroom makeover"],
            "reasoning": "coverage",
        }
        return json.dumps(data)

    gen = QueryGenerator(MockLLMClient(responder), renderer)
    out = gen.generate(query="modern bedroom ideas", analyzed_query={"intent": "informational"})
    assert out.primary_query
    assert out.broad_queries


def test_task_orchestrator(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "steps": [
                {"tool": "blog_retriever", "purpose": "tips", "inputs": {}, "needs_context": False}
            ],
            "parallelizable": True,
            "reasoning": "independent",
        }
        return json.dumps(data)

    orch = TaskOrchestrator(MockLLMClient(responder), renderer)
    out = orch.plan(analyzed_query={"intent": "MIXED"}, available_tools={})
    assert out.steps and out.parallelizable is True


def test_retrieval_planner(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "collection": "blog_chunks_v3",
            "methods": ["hybrid"],
            "parameters": {"k": 20, "alpha": 0.6},
            "filters": {},
            "sort": None,
            "reasoning": "hybrid best",
        }
        return json.dumps(data)

    planner = RetrievalPlanner(MockLLMClient(responder), renderer)
    out = planner.plan(
        query_analysis=type("QA", (), {"__dict__": {"intent": "ADVICE"}})(),
        collections=["blog_chunks_v3"],
        collection_capabilities={},
        default_params={"k": 20},
    )
    assert out.collection == "blog_chunks_v3"


def test_context_assembler(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "context": "[1] Content...",
            "citations": [{"id": "1", "source": "A", "title": "X"}],
            "selected_chunk_ids": ["1"],
            "reasoning": "balanced",
            "estimated_tokens": 120,
            "unique_sources": 1,
        }
        return json.dumps(data)

    assembler = ContextAssembler(MockLLMClient(responder), renderer)
    out = assembler.assemble(retrieved_chunks=[{"id": "1", "payload": {"text": "..."}}], query="q")
    assert out.context and out.selected_chunk_ids


def test_llm_generator(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {"answer": "A [1]", "inline_citations": ["1"], "grounding_warnings": []}
        return json.dumps(data)

    gen = LLMGenerator(MockLLMClient(responder), renderer)
    out = gen.generate(assembled_context="ctx", query="q", citations=[{"id": "1"}], style="advice")
    assert "A" in out.answer


def test_evaluator(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "grounding_score": 0.9,
            "coverage_score": 0.85,
            "citation_quality": 0.9,
            "action": "accept",
            "improvement_notes": [],
            "reasoning": "good",
        }
        return json.dumps(data)

    ev = ResponseEvaluator(MockLLMClient(responder), renderer)
    out = ev.evaluate(answer="A", context="ctx", query="q", citations=[])
    assert out.action == "accept"


def test_refiner(renderer: PromptRenderer) -> None:
    def responder(messages):
        data = {
            "refined_answer": "A+",
            "improvements_applied": ["added citation"],
            "refinement_reasoning": "better",
        }
        return json.dumps(data)

    ref = ResponseRefiner(MockLLMClient(responder), renderer)
    out = ref.refine(answer="A", evaluation={"grounding": 0.7}, context="ctx", query="q")
    assert out.refined_answer.startswith("A")


if __name__ == "__main__":
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__]))
