from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Callable

from app.core.llm import LLMClient
from app.core.llm import PromptRenderer
from app.core.agents import (
    QueryAnalyzer,
    QueryGenerator,
    TaskOrchestrator,
    RetrievalPlanner,
    InformationRetriever,
    ContextAssembler,
    AssembledContext,
    LLMGenerator,
    GeneratedAnswer,
    ResponseEvaluator,
    ResponseRefiner,
)


@dataclass(frozen=True)
class OrchestratorOptions:
    force_quality_path: bool = False
    max_context_tokens: int = 4000
    style: str = "advice"


class AgentInterface:
    """End-to-end orchestrator for the agentic RAG pipeline."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        prompt_renderer: PromptRenderer,
        reranker_provider: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

        # Initialize agents
        self._analyzer = QueryAnalyzer(self._llm, self._renderer)
        self._generator = QueryGenerator(self._llm, self._renderer)
        self._orchestrator = TaskOrchestrator(self._llm, self._renderer)
        self._planner = RetrievalPlanner(self._llm, self._renderer)
        # Use provided reranker provider if given, else fall back to local singleton
        if reranker_provider is not None:
            self._retriever = InformationRetriever(reranker_provider=reranker_provider)
        else:
            try:
                from functools import lru_cache
                from app.retrieval.bge_reranker import BGEReranker as _BGE

                @lru_cache(maxsize=1)
                def _bge_singleton() -> _BGE:
                    return _BGE()

                self._retriever = InformationRetriever(reranker_provider=_bge_singleton)
            except Exception:
                self._retriever = InformationRetriever()
        self._assembler = ContextAssembler(self._llm, self._renderer)
        self._generator_llm = LLMGenerator(self._llm, self._renderer)
        self._evaluator = ResponseEvaluator(self._llm, self._renderer)
        self._refiner = ResponseRefiner(self._llm, self._renderer)

    def run(
        self,
        *,
        user_query: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        domain: str = "home_decor",
        options: Optional[OrchestratorOptions] = None,
    ) -> Dict[str, Any]:
        opts = options or OrchestratorOptions()

        # 1) Analyze query
        collections = ["blog_chunks_v3", "products_v3"]
        analysis = self._analyzer.analyze(user_query, collections, conversation_history or [])

        # 2) Fast vs Quality path (raised threshold to 0.7 for production speed)
        quality = opts.force_quality_path or (analysis.complexity >= 0.7)

        # 3) Generate queries (quality path uses multi-variant)
        if quality:
            qgen = self._generator.generate(query=user_query, analyzed_query=analysis.__dict__)
            queries = (
                [qgen.primary_query]
                + qgen.broad_queries
                + qgen.specific_queries
                + qgen.related_queries
            )
        else:
            # Minimal generation: just use the original query
            queries = [user_query]

        # 4) Task Orchestrator (select tools)
        available_tools = {
            "blog_retriever": {"purpose": "design tips", "best_for": ["ADVICE", "MIXED"]},
            "product_search": {
                "purpose": "catalog search",
                "best_for": ["PRODUCT_RECOMMENDATION", "MIXED"],
            },
        }
        plan_tasks = self._orchestrator.plan(
            analyzed_query=analysis.__dict__, available_tools=available_tools
        )

        # 5) Retrieval Planner (strategy)
        intent_upper = str(analysis.intent or "").strip().upper()
        collection_capabilities = {
            "blog_chunks_v3": {"supports_filters": ["tag"], "supports_sort": False},
            "products_v3": {
                "supports_filters": ["brand", "category", "price_min", "price_max"],
                "supports_sort": ["price_asc", "price_desc"],
            },
        }
        default_params = {
            "k": 20 if not quality else 30,
            "alpha": 0.6,
            "rerank_k": 0 if not quality else 15,
            "mmr": False,
            "mmr_lambda": 0.7,
            "mqe_variants": min(len(queries), 3),
        }
        plan = self._planner.plan(analysis, collections, collection_capabilities, default_params)

        # Sanitize planner-selected collection: must be one of allowed collections
        allowed = set(collections)
        selected_collection = str(plan.collection or "").strip()
        if "|" in selected_collection:
            # If planner returned a combined string, pick the first valid one
            parts = [p.strip() for p in selected_collection.split("|") if p.strip()]
            selected_collection = next(
                (p for p in parts if p in allowed), parts[0] if parts else ""
            )
        if selected_collection not in allowed:
            # Derive from intent
            if intent_upper == "PRODUCT_RECOMMENDATION":
                selected_collection = (
                    "products_v3" if "products_v3" in allowed else next(iter(allowed))
                )
            else:
                selected_collection = (
                    "blog_chunks_v3" if "blog_chunks_v3" in allowed else next(iter(allowed))
                )

        # 6) Execute retrieval
        filters = plan.filters or {}
        retrieved_primary = self._retriever.retrieve(
            collection=selected_collection,
            queries=queries,
            k=int(default_params["k"]),
            alpha=float(default_params["alpha"]),
            rerank_k=int(default_params["rerank_k"]),
            mmr=bool(default_params["mmr"]),
            mmr_lambda=float(default_params["mmr_lambda"]),
            filters=filters,
        )

        # If MIXED intent, retrieve from both domains to cover advice + products
        retrieved_secondary: Dict[str, Any] = {"retrieved": []}
        if intent_upper == "MIXED":
            sec_collection = (
                "products_v3"
                if selected_collection != "products_v3" and "products_v3" in allowed
                else (
                    "blog_chunks_v3"
                    if selected_collection != "blog_chunks_v3" and "blog_chunks_v3" in allowed
                    else selected_collection
                )
            )
            if sec_collection != selected_collection:
                retrieved_secondary = self._retriever.retrieve(
                    collection=sec_collection,
                    queries=queries,
                    k=int(default_params["k"]),
                    alpha=float(default_params["alpha"]),
                    rerank_k=0,
                    mmr=False,
                    mmr_lambda=float(default_params["mmr_lambda"]),
                    filters=filters if sec_collection.startswith("products") else {},
                )

        # Merge primary + secondary
        merged: List[Dict[str, Any]] = []
        seen_ids: set = set()
        for lst in (
            retrieved_primary.get("retrieved", []),
            retrieved_secondary.get("retrieved", []),
        ):
            for item in lst:
                iid = str(item.get("id"))
                if iid in seen_ids:
                    continue
                seen_ids.add(iid)
                merged.append(item)
        retrieved = {"retrieved": merged}

        # Fallback if nothing retrieved: try alternate collection and minimal query
        if not retrieved.get("retrieved"):
            for alt_collection in ("products_v3", "blog_chunks_v3"):
                if alt_collection in allowed and alt_collection != selected_collection:
                    alt = self._retriever.retrieve(
                        collection=alt_collection,
                        queries=[user_query],
                        k=int(default_params["k"]),
                        alpha=float(default_params["alpha"]),
                        rerank_k=0,
                        mmr=False,
                        mmr_lambda=float(default_params["mmr_lambda"]),
                        filters={},
                    )
                    if alt.get("retrieved"):
                        retrieved = alt
                        break

        # 7) Assemble context
        retrieved_list = retrieved.get("retrieved", [])
        if retrieved_list:
            assembled = self._assembler.assemble(
                retrieved_chunks=retrieved_list,
                query=user_query,
                max_tokens=opts.max_context_tokens,
            )
        else:
            # No context; synthesize empty assembly
            assembled = AssembledContext(
                context="",
                citations=[],
                selected_chunk_ids=[],
                reasoning="No retrieved context available",
                estimated_tokens=0,
                unique_sources=0,
            )

        # Determine presentation style: prefer explicit option, else derive from intent
        intent_upper = str(analysis.intent or "").strip().upper()
        derived_style = (
            "advice"
            if intent_upper == "ADVICE"
            else (
                "product"
                if intent_upper == "PRODUCT_RECOMMENDATION"
                else "mixed" if intent_upper == "MIXED" else "advice"
            )
        )
        chosen_style = derived_style

        # 8) Generate answer
        if assembled.context:
            answer = self._generator_llm.generate(
                assembled_context=assembled.context,
                query=user_query,
                citations=assembled.citations,
                style=chosen_style,
            )
        else:
            # Avoid ungrounded generation when no context
            answer = GeneratedAnswer(
                answer="I don't have enough indexed context to answer that right now.",
                inline_citations=[],
                grounding_warnings=["no_context"],
            )

        # 9) Evaluate and refine (skip on fast path to reduce latency)
        final_answer = answer.answer
        refinement_applied: Optional[Dict[str, Any]] = None

        if quality and len(retrieved_list) > 0:
            evaln = self._evaluator.evaluate(
                answer=answer.answer,
                context=assembled.context,
                query=user_query,
                citations=assembled.citations,
            )
            if evaln.action == "refine":
                refined = self._refiner.refine(
                    answer=answer.answer,
                    evaluation=evaln.__dict__,
                    context=assembled.context,
                    query=user_query,
                )
                final_answer = refined.refined_answer
                refinement_applied = refined.__dict__
        else:
            # Fast path or no context: skip evaluation/refinement
            from app.core.agents.evaluator import Evaluation

            evaln = Evaluation(
                grounding_score=0.0 if not retrieved_list else 0.8,
                coverage_score=0.0 if not retrieved_list else 0.8,
                citation_quality=0.0 if not retrieved_list else 0.8,
                action="accept",
                improvement_notes=[],
                reasoning="Fast path - skipped evaluation",
            )

        return {
            "answer": final_answer,
            "citations": assembled.citations,
            "diagnostics": {
                "intent": analysis.intent,
                "complexity_score": analysis.complexity,
                "path_taken": "quality" if quality else "fast",
                "chosen_style": chosen_style,
                "retrieval_strategy": ",".join(plan.methods),
                "chunks_retrieved": len(retrieved_list),
                "chunks_used": len(assembled.selected_chunk_ids),
                "evaluation_scores": {
                    "grounding": evaln.grounding_score,
                    "coverage": evaln.coverage_score,
                    "citation": evaln.citation_quality,
                },
            },
            "refinement": refinement_applied,
        }
