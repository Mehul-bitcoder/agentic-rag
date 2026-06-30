import sys
import os
import time
from typing import Any, Dict

# Ensure `app` package is importable when running directly
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_BACKEND_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_BACKEND_DIR not in sys.path:
    sys.path.insert(0, PROJECT_BACKEND_DIR)

from app.config import get_settings
from app.core.llm.client import LLMClient, Message
from app.core.llm.prompt_renderer import PromptRenderer
from app.core.agents import (
    QueryAnalyzer,
    QueryGenerator,
    TaskOrchestrator,
    RetrievalPlanner,
    InformationRetriever,
    ContextAssembler,
    LLMGenerator,
    ResponseEvaluator,
    ResponseRefiner,
)


def elapsed_ms(start: float, end: float) -> float:
    return round((end - start) * 1000.0, 2)


def truncate(txt: str, limit: int = 400) -> str:
    if not isinstance(txt, str):
        return str(txt)
    return txt if len(txt) <= limit else txt[: limit - 3] + "..."


def main() -> None:
    import json

    query = " ".join(sys.argv[1:]).strip() or "kitchen design ideas"

    settings = get_settings()
    if not settings.openai.api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in backend/.env")

    # Aggressive latency caps for diagnostics
    llm = LLMClient(
        api_key=settings.openai.api_key,
        model=settings.openai.model,
        request_timeout_seconds=settings.openai.timeout_seconds,
    )
    renderer = PromptRenderer(domain=settings.domain)

    analyzer = QueryAnalyzer(llm, renderer)
    qgen = QueryGenerator(llm, renderer)
    orchestrator = TaskOrchestrator(llm, renderer)
    planner = RetrievalPlanner(llm, renderer)
    retriever = InformationRetriever()
    assembler = ContextAssembler(llm, renderer)
    generator = LLMGenerator(llm, renderer)
    evaluator = ResponseEvaluator(llm, renderer)
    refiner = ResponseRefiner(llm, renderer)

    timings: Dict[str, float] = {}

    print(f"Query: {query}")

    # 1) Analyze
    t0 = time.perf_counter()
    analysis = analyzer.analyze(query, ["blog_chunks_v3", "products_v3"], [])
    t1 = time.perf_counter()
    timings["analyze_ms"] = elapsed_ms(t0, t1)
    print(
        "analyze.out:",
        json.dumps(
            {
                "intent": analysis.intent,
                "complexity": analysis.complexity,
                "entities": analysis.entities,
            }
        )[:600],
    )

    # 2) Generate queries (cap length via downstream generator; this agent returns strings only)
    t2 = time.perf_counter()
    gen = qgen.generate(query=query, analyzed_query=analysis.__dict__)
    t3 = time.perf_counter()
    timings["query_gen_ms"] = elapsed_ms(t2, t3)
    queries = [gen.primary_query] + gen.broad_queries[:1] + gen.specific_queries[:1]
    print("query_gen.out:", queries[:6])

    # 3) Orchestrator plan
    tools = {
        "blog_retriever": {"purpose": "design tips"},
        "product_search": {"purpose": "catalog"},
    }
    t4 = time.perf_counter()
    plan_tasks = orchestrator.plan(analyzed_query=analysis.__dict__, available_tools=tools)
    t5 = time.perf_counter()
    timings["task_orchestrator_ms"] = elapsed_ms(t4, t5)
    print("task_orchestrator.out:", [s.tool for s in plan_tasks.steps])

    # 4) Retrieval plan
    caps = {
        "blog_chunks_v3": {"supports_filters": ["tag"], "supports_sort": False},
        "products_v3": {
            "supports_filters": ["brand", "category", "price_min", "price_max"],
            "supports_sort": ["price_asc", "price_desc"],
        },
    }
    defaults = {
        "k": 20,
        "alpha": 0.6,
        "rerank_k": 0,
        "mmr": False,
        "mmr_lambda": 0.7,
        "mqe_variants": len(queries),
    }
    t6 = time.perf_counter()
    rplan = planner.plan(analysis, ["blog_chunks_v3", "products_v3"], caps, defaults)
    t7 = time.perf_counter()
    timings["retrieval_planner_ms"] = elapsed_ms(t6, t7)
    print(
        "retrieval_planner.out:",
        {"collection": rplan.collection, "methods": rplan.methods, "params": rplan.parameters},
    )

    # Sanitize collection: pick a single valid collection based on intent
    intent_upper = str(analysis.intent or "").strip().upper()
    selected_collection = (rplan.collection or "blog_chunks_v3").strip()
    if "|" in selected_collection:
        parts = [p.strip() for p in selected_collection.split("|") if p.strip()]
        if intent_upper == "PRODUCT_RECOMMENDATION":
            selected_collection = "products_v3" if "products_v3" in parts else parts[-1]
        elif intent_upper == "MIXED":
            # Prefer blogs for primary retrieval in profiling to keep single-path
            selected_collection = "blog_chunks_v3" if "blog_chunks_v3" in parts else parts[0]
        else:
            selected_collection = "blog_chunks_v3" if "blog_chunks_v3" in parts else parts[0]

    # 5) Retrieve (no rerank to keep it deterministic here)
    t8 = time.perf_counter()
    retrieved = retriever.retrieve(
        collection=selected_collection,
        queries=queries,
        k=min(20, int(defaults["k"])),
        alpha=float(defaults["alpha"]),
        rerank_k=0,
        mmr=False,
        mmr_lambda=float(defaults["mmr_lambda"]),
        filters=rplan.filters,
    )
    t9 = time.perf_counter()
    timings["retrieve_ms"] = elapsed_ms(t8, t9)
    print("retrieve.out:", {"retrieved": len(retrieved.get("retrieved", []))})

    # 6) Assemble context (cap tokens internally via agent config)
    chunks = retrieved.get("retrieved", [])
    t10 = time.perf_counter()
    assembled = assembler.assemble(retrieved_chunks=chunks, query=query, max_tokens=800)
    t11 = time.perf_counter()
    timings["assemble_ms"] = elapsed_ms(t10, t11)
    print(
        "assemble.out:",
        {"tokens": assembled.estimated_tokens, "used": len(assembled.selected_chunk_ids)},
    )

    # 7) Generate (cap completion)
    t12 = time.perf_counter()
    answer = generator.generate(
        assembled_context=assembled.context,
        query=query,
        citations=assembled.citations,
        style="advice",
    )
    t13 = time.perf_counter()
    timings["generate_ms"] = elapsed_ms(t12, t13)
    print("generate.out:", truncate(answer.answer))

    # 8) Evaluate (JSON only)
    t14 = time.perf_counter()
    evaln = evaluator.evaluate(
        answer=answer.answer,
        context=assembled.context,
        query=query,
        citations=assembled.citations,
    )
    t15 = time.perf_counter()
    timings["evaluate_ms"] = elapsed_ms(t14, t15)
    print(
        "evaluate.out:",
        {
            "grounding": evaln.grounding_score,
            "coverage": evaln.coverage_score,
            "citation": evaln.citation_quality,
            "action": evaln.action,
        },
    )

    # 9) Refine (conditional)
    if evaln.action == "refine":
        t16 = time.perf_counter()
        refined = refiner.refine(
            answer=answer.answer,
            evaluation=evaln.__dict__,
            context=assembled.context,
            query=query,
        )
        t17 = time.perf_counter()
        timings["refine_ms"] = elapsed_ms(t16, t17)
        print("refine.out:", truncate(refined.refined_answer))
    else:
        timings["refine_ms"] = 0.0

    total = sum(timings.values())
    print("timings_ms:", {**timings, "total_ms": round(total, 2)})


if __name__ == "__main__":
    main()
