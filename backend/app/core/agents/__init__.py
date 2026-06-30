from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable


@runtime_checkable
class BaseAgent(Protocol):
    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]: ...


from .query_analyzer import QueryAnalyzer, QueryAnalysis  # noqa: F401
from .retrieval_planner import RetrievalPlanner, RetrievalPlan  # noqa: F401
from .query_generator import QueryGenerator, QueryGeneration  # noqa: F401
from .task_orchestrator import TaskOrchestrator, TaskPlan, TaskStep  # noqa: F401
from .information_retriever import (
    InformationRetriever,
    RetrievalDiagnostics,
    RetrievedItem,
)  # noqa: F401
from .context_assembler import ContextAssembler, AssembledContext  # noqa: F401
from .generator import LLMGenerator, GeneratedAnswer  # noqa: F401
from .evaluator import ResponseEvaluator, Evaluation  # noqa: F401
from .refiner import ResponseRefiner, RefinedAnswer  # noqa: F401
from .interface import AgentInterface, OrchestratorOptions  # noqa: F401

__all__ = [
    "BaseAgent",
    "QueryAnalyzer",
    "QueryAnalysis",
    "RetrievalPlanner",
    "RetrievalPlan",
    "QueryGenerator",
    "QueryGeneration",
    "TaskOrchestrator",
    "TaskPlan",
    "TaskStep",
    "InformationRetriever",
    "RetrievalDiagnostics",
    "RetrievedItem",
    "ContextAssembler",
    "AssembledContext",
    "LLMGenerator",
    "GeneratedAnswer",
    "ResponseEvaluator",
    "Evaluation",
    "ResponseRefiner",
    "RefinedAnswer",
    "AgentInterface",
    "OrchestratorOptions",
]
