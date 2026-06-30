import sys
import os
import time
from typing import Any, Dict, List

# Ensure `app` package is importable when running directly
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_BACKEND_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_BACKEND_DIR not in sys.path:
    sys.path.insert(0, PROJECT_BACKEND_DIR)

from app.config import get_settings
from app.core.llm.client import LLMClient, Message
from app.core.llm.prompt_renderer import PromptRenderer
from app.core.agents import (
    LLMGenerator,
    InformationRetriever,
)


def elapsed_ms(start: float, end: float) -> float:
    return round((end - start) * 1000.0, 2)


def truncate(txt: str, limit: int = 400) -> str:
    if not isinstance(txt, str):
        return str(txt)
    return txt if len(txt) <= limit else txt[: limit - 3] + "..."


def deterministic_assemble(
    retrieved: List[Dict[str, Any]],
    *,
    token_budget_chars: int = 6000,
    max_items: int = 8,
) -> Dict[str, Any]:
    # Sort by score desc; ensure simple source diversity via doc_id or url if present
    def source_id(p: Dict[str, Any]) -> str:
        payload = p.get("payload", {})
        return str(payload.get("source_id") or payload.get("url") or payload.get("path") or "")

    taken_sources = set()
    selected: List[Dict[str, Any]] = []
    for item in sorted(retrieved, key=lambda x: float(x.get("score", 0.0)), reverse=True):
        sid = source_id(item)
        if sid and sid in taken_sources:
            continue
        selected.append(item)
        if sid:
            taken_sources.add(sid)
        if len(selected) >= max_items:
            break

    context_parts: List[str] = []
    citations: List[Dict[str, Any]] = []
    used_ids: List[str] = []
    total_chars = 0
    for item in selected:
        payload = item.get("payload", {})
        text = str(payload.get("text") or payload.get("content") or payload.get("title") or "")
        snippet = text.strip()
        if not snippet:
            continue
        # Add with a simple header for traceability
        chunk = f"[CID:{item.get('id')}]\n{snippet}\n"
        if total_chars + len(chunk) > token_budget_chars:
            break
        context_parts.append(chunk)
        citations.append(
            {
                "id": str(item.get("id")),
                "score": float(item.get("score", 0.0)),
                "meta": {
                    "title": payload.get("title"),
                    "url": payload.get("url"),
                    "path": payload.get("path"),
                },
            }
        )
        used_ids.append(str(item.get("id")))
        total_chars += len(chunk)

    return {
        "context": "\n\n".join(context_parts),
        "citations": citations,
        "used_ids": used_ids,
        "estimated_tokens": int(total_chars / 3.5),  # rough char→token estimate
        "unique_sources": len(taken_sources) if taken_sources else len(used_ids),
    }


def main() -> None:
    import json

    query = " ".join(sys.argv[1:]).strip() or "kitchen design ideas"

    settings = get_settings()
    if not settings.openai.api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in backend/.env")

    llm = LLMClient(
        api_key=settings.openai.api_key,
        model=settings.openai.model,
        request_timeout_seconds=settings.openai.timeout_seconds,
    )
    renderer = PromptRenderer(domain=settings.domain)

    retriever = InformationRetriever()
    generator = LLMGenerator(llm, renderer)

    timings: Dict[str, float] = {}

    print(f"Query: {query}")

    # 1) Lightweight query rewrite + routing (single fast LLM call, no JSON mode)
    t0 = time.perf_counter()
    rewrite_system = (
        "You are a fast query rewriter and router. Rewrite the user's latest turn into a single,\n"
        "search-optimized query grounded in the ongoing conversation. Also generate 1-2 semantic variants.\n"
        "Choose ROUTE as exactly ONE of: blogs OR products OR both.\n"
        "For design advice, tips, how-to questions: choose 'blogs'.\n"
        "For specific product recommendations, prices, comparisons: choose 'products'.\n"
        "For mixed needs (both advice and products): choose 'both'.\n"
        "Return exactly four lines:\n"
        "Q: [main query]\n"
        "V1: [semantic variant 1]\n"
        "V2: [semantic variant 2]\n"
        "ROUTE: [blogs|products|both]"
    )
    messages = [
        Message(role="system", content=rewrite_system),
        Message(role="user", content=f"Conversation:\n{query}"),
    ]
    rw = llm.chat(messages, temperature=0.1, max_tokens=64)
    rw_text = rw["message"]["content"] or ""
    main_q = None
    alt_q = None
    route = None
    for line in rw_text.splitlines():
        line_lower = line.strip().lower()
        if line_lower.startswith("q:") and main_q is None:
            main_q = line.split(":", 1)[-1].strip()
        elif line_lower.startswith("v1:") and alt_q is None:
            alt_q = line.split(":", 1)[-1].strip()
        elif line_lower.startswith("route:") and route is None:
            route_text = line.split(":", 1)[-1].strip().lower()
            # Extract just the route word, handling cases like "blogs|products"
            if "blogs" in route_text:
                route = "blogs"
            elif "products" in route_text:
                route = "products"
            elif "both" in route_text:
                route = "both"
    # Use main query + 1-2 variants for better recall
    queries = [q for q in [main_q or query, alt_q] if q]
    t1 = time.perf_counter()
    timings["rewrite_ms"] = elapsed_ms(t0, t1)
    print("rewrite.out:", queries)

    # Determine collections to search
    collections_to_search = []
    if route == "products":
        collections_to_search = ["products_v3"]
    elif route == "both" or route == "mixed":
        collections_to_search = ["blog_chunks_v3", "products_v3"]
    else:  # default to blogs
        collections_to_search = ["blog_chunks_v3"]

    print("route.out:", route or "blogs")
    print("collections.out:", collections_to_search)

    # Conversation-aware retrieval parameters
    # Adjust k based on query complexity and number of collections
    base_k = min(20, settings.retrieval.default_k)
    if len(collections_to_search) > 1:
        k_per_collection = max(8, base_k // 2)  # Smaller k per collection for multi-collection
    else:
        k_per_collection = base_k

    # Adjust alpha based on query type (more dense for products, more BM25 for blogs)
    alpha = 0.7 if route == "products" else 0.6

    # 2) Retrieval (hybrid, with diversity/MMR disabled by default here)
    t2 = time.perf_counter()
    all_items = []

    # Search each collection and combine results
    for collection in collections_to_search:
        retrieved = retriever.retrieve(
            collection=collection,
            queries=queries,
            k=k_per_collection,
            alpha=alpha,
            rerank_k=0,
            mmr=False,
            mmr_lambda=0.7,
            filters={},
        )
        items = retrieved.get("retrieved", [])
        # Add collection metadata to each item
        for item in items:
            item["collection"] = collection
        all_items.extend(items)

    # Sort combined results by score and take top k
    all_items.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    items = all_items[: min(20, settings.retrieval.default_k)]

    t3 = time.perf_counter()
    timings["retrieve_ms"] = elapsed_ms(t2, t3)
    print(
        "retrieve.out:",
        {"retrieved": len(items), "collections_searched": len(collections_to_search)},
    )

    # 3) Deterministic assembly (no LLM)
    t4 = time.perf_counter()
    assembled = deterministic_assemble(items, token_budget_chars=2500, max_items=4)
    t5 = time.perf_counter()
    timings["assemble_ms"] = elapsed_ms(t4, t5)
    print(
        "assemble.out:",
        {"tokens": assembled["estimated_tokens"], "used": len(assembled["used_ids"])},
    )

    # 4) Final generation (single LLM call with self-check instruction)
    t6 = time.perf_counter()

    # Add self-check instruction to the context
    enhanced_context = (
        f"{assembled['context']}\n\n"
        f"Instructions: Answer the user's question using the provided context. "
        f"Cite sources with [1], [2], etc. If the context doesn't fully address the question, "
        f"acknowledge limitations and suggest what additional information might help."
    )

    answer = generator.generate(
        assembled_context=enhanced_context,
        query=query,
        citations=assembled["citations"],
        style="advice",
        enforce_json=False,
        max_tokens=256,
        temperature=0.2,
    )
    t7 = time.perf_counter()
    timings["generate_ms"] = elapsed_ms(t6, t7)
    print("generate.out:", truncate(answer.answer))

    # 5) Async quality evaluation (non-blocking, for metrics only)
    def async_evaluate():
        try:
            from app.core.agents import ResponseEvaluator

            evaluator = ResponseEvaluator(llm, renderer)
            eval_result = evaluator.evaluate(
                answer=answer.answer,
                context=assembled["context"],
                query=query,
                citations=assembled["citations"],
            )
            print(
                "async_eval.out:",
                {
                    "grounding": eval_result.grounding_score,
                    "coverage": eval_result.coverage_score,
                    "action": eval_result.action,
                },
            )
        except Exception as e:
            print("async_eval.out:", {"error": str(e)})

    # Run evaluation in background (non-blocking)
    import threading

    eval_thread = threading.Thread(target=async_evaluate)
    eval_thread.start()

    total = sum(timings.values())
    print("timings_ms:", {**timings, "total_ms": round(total, 2)})


if __name__ == "__main__":
    main()
