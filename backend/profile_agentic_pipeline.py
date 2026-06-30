#!/usr/bin/env python3
"""
Profile the complete agentic pipeline to understand actual bottlenecks.
This will measure each agent's execution time and identify optimization opportunities.
"""

import asyncio
import time
import json
from typing import Dict, Any, List
from dataclasses import dataclass

from app.config import get_settings
from app.core.llm.client import LLMClient
from app.core.llm.prompt_renderer import PromptRenderer
from app.core.agents import AgentInterface, OrchestratorOptions


@dataclass
class AgentTiming:
    agent_name: str
    start_time: float
    end_time: float
    duration_ms: float
    success: bool
    error: str = ""


class AgenticPipelineProfiler:
    """Profiles each agent in the pipeline to identify bottlenecks."""

    def __init__(self):
        self.settings = get_settings()
        self.llm_client = LLMClient(
            api_key=self.settings.openai.api_key,
            model=self.settings.openai.model,
            request_timeout_seconds=self.settings.openai.timeout_seconds,
        )
        self.prompt_renderer = PromptRenderer(domain=self.settings.domain)
        self.orchestrator = AgentInterface(
            llm_client=self.llm_client,
            prompt_renderer=self.prompt_renderer,
        )
        self.timings: List[AgentTiming] = []

    def profile_agent(self, agent_name: str, agent_func, *args, **kwargs):
        """Profile a single agent execution."""
        start_time = time.perf_counter()
        try:
            result = agent_func(*args, **kwargs)
            end_time = time.perf_counter()
            duration_ms = (end_time - start_time) * 1000

            timing = AgentTiming(
                agent_name=agent_name,
                start_time=start_time,
                end_time=end_time,
                duration_ms=duration_ms,
                success=True,
            )
            self.timings.append(timing)
            print(f"✅ {agent_name}: {duration_ms:.2f}ms")
            return result

        except Exception as e:
            end_time = time.perf_counter()
            duration_ms = (end_time - start_time) * 1000

            timing = AgentTiming(
                agent_name=agent_name,
                start_time=start_time,
                end_time=end_time,
                duration_ms=duration_ms,
                success=False,
                error=str(e),
            )
            self.timings.append(timing)
            print(f"❌ {agent_name}: {duration_ms:.2f}ms - ERROR: {e}")
            raise

    def profile_full_pipeline(
        self, user_query: str, force_quality_path: bool = True
    ) -> Dict[str, Any]:
        """Profile the complete agentic pipeline step by step."""
        print(f"\n🔍 Profiling Full Agentic Pipeline")
        print(f"Query: '{user_query}'")
        print(f"Quality Path: {force_quality_path}")
        print("=" * 60)

        total_start = time.perf_counter()

        try:
            # Step 1: Query Analyzer
            print("\n1️⃣ Query Analyzer")
            analysis = self.profile_agent(
                "QueryAnalyzer",
                self.orchestrator._analyzer.analyze,
                user_query,
                ["blog_chunks_v3", "products_v3"],
                [],
            )

            # Step 2: Query Generator (quality path only)
            if force_quality_path:
                print("\n2️⃣ Query Generator")
                qgen = self.profile_agent(
                    "QueryGenerator",
                    self.orchestrator._generator.generate,
                    query=user_query,
                    analyzed_query=analysis.__dict__,
                )
                queries = (
                    [qgen.primary_query]
                    + qgen.broad_queries
                    + qgen.specific_queries
                    + qgen.related_queries
                )
            else:
                print("\n2️⃣ Query Generator (SKIPPED - fast path)")
                queries = [user_query]

            # Step 3: Task Orchestrator
            print("\n3️⃣ Task Orchestrator")
            available_tools = {
                "blog_retriever": {"purpose": "design tips", "best_for": ["ADVICE", "MIXED"]},
                "product_search": {
                    "purpose": "catalog search",
                    "best_for": ["PRODUCT_RECOMMENDATION", "MIXED"],
                },
            }
            plan_tasks = self.profile_agent(
                "TaskOrchestrator",
                self.orchestrator._orchestrator.plan,
                analyzed_query=analysis.__dict__,
                available_tools=available_tools,
            )

            # Step 4: Retrieval Planner
            print("\n4️⃣ Retrieval Planner")
            intent_upper = str(analysis.intent or "").strip().upper()
            collection_capabilities = {
                "blog_chunks_v3": {"supports_filters": ["tag"], "supports_sort": False},
                "products_v3": {
                    "supports_filters": ["brand", "category", "price_min", "price_max"],
                    "supports_sort": ["price_asc", "price_desc"],
                },
            }
            default_params = {
                "k": 20 if not force_quality_path else 30,
                "alpha": 0.6,
                "rerank_k": 0 if not force_quality_path else 15,
                "mmr": False,
                "mmr_lambda": 0.7,
                "mqe_variants": min(len(queries), 3),
            }
            plan = self.profile_agent(
                "RetrievalPlanner",
                self.orchestrator._planner.plan,
                analysis,
                ["blog_chunks_v3", "products_v3"],
                collection_capabilities,
                default_params,
            )

            # Step 5: Information Retriever (no LLM call)
            print("\n5️⃣ Information Retriever")
            start_time = time.perf_counter()
            try:
                # Sanitize collection selection
                allowed = {"blog_chunks_v3", "products_v3"}
                selected_collection = str(plan.collection or "").strip()
                if selected_collection not in allowed:
                    if intent_upper == "PRODUCT_RECOMMENDATION":
                        selected_collection = "products_v3"
                    else:
                        selected_collection = "blog_chunks_v3"

                filters = plan.filters or {}
                retrieved_primary = self.orchestrator._retriever.retrieve(
                    collection=selected_collection,
                    queries=queries,
                    k=int(default_params["k"]),
                    alpha=float(default_params["alpha"]),
                    rerank_k=int(default_params["rerank_k"]),
                    mmr=bool(default_params["mmr"]),
                    mmr_lambda=float(default_params["mmr_lambda"]),
                    filters=filters,
                )

                # Handle MIXED intent secondary retrieval
                retrieved_secondary = {"retrieved": []}
                if intent_upper == "MIXED":
                    sec_collection = (
                        "products_v3" if selected_collection != "products_v3" else "blog_chunks_v3"
                    )
                    if sec_collection != selected_collection:
                        retrieved_secondary = self.orchestrator._retriever.retrieve(
                            collection=sec_collection,
                            queries=queries,
                            k=int(default_params["k"]),
                            alpha=float(default_params["alpha"]),
                            rerank_k=0,
                            mmr=False,
                            mmr_lambda=float(default_params["mmr_lambda"]),
                            filters=filters if sec_collection.startswith("products") else {},
                        )

                # Merge results
                merged = []
                seen_ids = set()
                for lst in (
                    retrieved_primary.get("retrieved", []),
                    retrieved_secondary.get("retrieved", []),
                ):
                    for item in lst:
                        iid = str(item.get("id"))
                        if iid not in seen_ids:
                            seen_ids.add(iid)
                            merged.append(item)
                retrieved = {"retrieved": merged}

                end_time = time.perf_counter()
                duration_ms = (end_time - start_time) * 1000
                print(f"✅ InformationRetriever: {duration_ms:.2f}ms")

            except Exception as e:
                end_time = time.perf_counter()
                duration_ms = (end_time - start_time) * 1000
                print(f"❌ InformationRetriever: {duration_ms:.2f}ms - ERROR: {e}")
                raise

            # Step 6: Context Assembler
            print("\n6️⃣ Context Assembler")
            retrieved_list = retrieved.get("retrieved", [])
            if retrieved_list:
                assembled = self.profile_agent(
                    "ContextAssembler",
                    self.orchestrator._assembler.assemble,
                    retrieved_chunks=retrieved_list,
                    query=user_query,
                    max_tokens=4000,
                )
            else:
                print("⚠️ No retrieved chunks - skipping context assembly")
                assembled = None

            # Step 7: LLM Generator
            print("\n7️⃣ LLM Generator")
            if assembled and assembled.context:
                answer = self.profile_agent(
                    "LLMGenerator",
                    self.orchestrator._generator_llm.generate,
                    assembled_context=assembled.context,
                    query=user_query,
                    blogs=assembled.citations,
                    products=assembled.citations,
                    style="advice",
                )
            else:
                print("⚠️ No context - skipping generation")
                answer = None

            # Step 8: Response Evaluator (quality path only)
            if force_quality_path and retrieved_list:
                print("\n8️⃣ Response Evaluator")
                evaln = self.profile_agent(
                    "ResponseEvaluator",
                    self.orchestrator._evaluator.evaluate,
                    answer=answer.answer if answer else "",
                    context=assembled.context if assembled else "",
                    query=user_query,
                    blogs=assembled.citations if assembled else [],
                    products=assembled.citations if assembled else [],
                )

                # Step 9: Response Refiner (if evaluation says refine)
                if evaln.action == "refine":
                    print("\n9️⃣ Response Refiner")
                    refined = self.profile_agent(
                        "ResponseRefiner",
                        self.orchestrator._refiner.refine,
                        answer=answer.answer if answer else "",
                        evaluation=evaln.__dict__,
                        context=assembled.context if assembled else "",
                        query=user_query,
                    )
                else:
                    print("\n9️⃣ Response Refiner (SKIPPED - evaluation says accept)")
            else:
                print("\n8️⃣ Response Evaluator (SKIPPED - fast path)")
                print("\n9️⃣ Response Refiner (SKIPPED - fast path)")

            total_end = time.perf_counter()
            total_duration_ms = (total_end - total_start) * 1000

            print("\n" + "=" * 60)
            print(
                f"🎯 TOTAL PIPELINE TIME: {total_duration_ms:.2f}ms ({total_duration_ms/1000:.2f}s)"
            )

            return {
                "total_time_ms": total_duration_ms,
                "agent_timings": self.timings,
                "success": True,
                "result": {
                    "analysis": analysis.__dict__ if analysis else None,
                    "queries": queries,
                    "retrieved_count": len(retrieved_list),
                    "assembled": assembled.__dict__ if assembled else None,
                    "answer": answer.__dict__ if answer else None,
                },
            }

        except Exception as e:
            total_end = time.perf_counter()
            total_duration_ms = (total_end - total_start) * 1000
            print(f"\n❌ PIPELINE FAILED: {total_duration_ms:.2f}ms - ERROR: {e}")
            return {
                "total_time_ms": total_duration_ms,
                "agent_timings": self.timings,
                "success": False,
                "error": str(e),
            }

    def print_summary(self):
        """Print a summary of all agent timings."""
        print("\n📊 AGENT TIMING SUMMARY")
        print("=" * 60)

        total_llm_time = 0
        total_non_llm_time = 0

        for timing in self.timings:
            if timing.success:
                if timing.agent_name == "InformationRetriever":
                    total_non_llm_time += timing.duration_ms
                    print(f"🔍 {timing.agent_name:<20}: {timing.duration_ms:>8.2f}ms (Non-LLM)")
                else:
                    total_llm_time += timing.duration_ms
                    print(f"🤖 {timing.agent_name:<20}: {timing.duration_ms:>8.2f}ms (LLM)")
            else:
                print(f"❌ {timing.agent_name:<20}: {timing.duration_ms:>8.2f}ms (FAILED)")

        print("-" * 60)
        print(f"🤖 Total LLM Time:     {total_llm_time:>8.2f}ms ({total_llm_time/1000:.2f}s)")
        print(
            f"🔍 Total Non-LLM Time: {total_non_llm_time:>8.2f}ms ({total_non_llm_time/1000:.2f}s)"
        )
        print(f"📊 Total Pipeline:     {sum(t.duration_ms for t in self.timings):>8.2f}ms")


def main():
    """Run the profiling script."""
    profiler = AgenticPipelineProfiler()

    # Test queries
    test_queries = [
        "modern sofa for living room",
        "how to decorate a small bedroom",
        "what are the best lighting options for kitchen",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}: {query}")
        print("=" * 80)

        # Test both fast and quality paths
        for quality_path in [False, True]:
            path_name = "QUALITY" if quality_path else "FAST"
            print(f"\n🚀 Testing {path_name} PATH")

            result = profiler.profile_full_pipeline(query, force_quality_path=quality_path)
            profiler.print_summary()

            if result["success"]:
                print(f"\n✅ {path_name} PATH SUCCESS: {result['total_time_ms']:.2f}ms")
            else:
                print(f"\n❌ {path_name} PATH FAILED: {result['error']}")

            # Reset timings for next test
            profiler.timings = []

        print(f"\n{'='*80}")


if __name__ == "__main__":
    main()
