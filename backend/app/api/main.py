from __future__ import annotations

from typing import Any, Dict, List, Optional
import asyncio
from functools import lru_cache
import hashlib
import json
import time
import os

from fastapi import FastAPI, Query
from pydantic import BaseModel
from starlette.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest, Counter, Histogram
from starlette.responses import Response

from app.config import get_settings
from app.core.observability.logger import configure_logging
from app.core.observability.tracer import instrument_fastapi, setup_tracing
from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.openai_embed import embed_queries
from app.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    BM25Index,
    QueryResult,
)
from app.retrieval.rrf_weighted import weighted_hybrid
from app.retrieval.mqe import expand_query
from app.retrieval.qdrant_client import QdrantStore
from app.retrieval.reranker import LLMJudgeReranker, RankedDoc
from app.retrieval.bge_reranker import BGEReranker
from app.retrieval.reranker_provider import get_bge_reranker as _get_bge_reranker, warmup_reranker
from app.core.agents import QueryAnalyzer, RetrievalPlanner
from app.core.agents import AgentInterface, OrchestratorOptions
from app.core.llm import PromptRenderer
from app.core.llm import LLMClient, Message
from app.api.routers.chat_router import ChatRouter
from fastapi.middleware.cors import CORSMiddleware
from app.services.cache import Cache
from app.services.redis_client import get_redis


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, Any]]] = None
    force_quality_path: bool = False
    max_context_tokens: int = 4000


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.service_name, settings.log_level)
    # Quiet noisy third-party loggers; keep our structured logs
    import logging as _logging

    for _name in ("httpx", "qdrant_client", "urllib3", "opentelemetry"):
        try:
            _logging.getLogger(_name).setLevel(_logging.WARNING)
        except Exception:
            pass

    setup_tracing(settings.service_name, settings.observability.otel_exporter_otlp_endpoint)
    app = FastAPI(title=settings.service_name)
    instrument_fastapi(app)

    # CORS for local frontend dev
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include chat router
    chat_router = ChatRouter()
    app.include_router(chat_router.get_router())

    # Use shared reranker singleton provider (process-wide)
    # If an explicit ONNX path/backend/model are provided in settings, pass them through
    def get_bge_reranker() -> BGEReranker:
        s = settings
        backend_opt = getattr(s.reranker, "backend", None)
        onnx_opt = getattr(s.reranker, "onnx_path", None)
        model_opt = getattr(s.reranker, "model", None)
        if backend_opt or onnx_opt or model_opt:
            return BGEReranker(
                backend=backend_opt or "onnx",
                onnx_path=onnx_opt,
                model_name=model_opt or "BAAI/bge-reranker-large",
            )
        return _get_bge_reranker()

    async def _warmup_background() -> None:
        import structlog as _structlog

        _log = _structlog.get_logger()
        _log.info("warmup_start", message="warming collections and model")
        try:
            # Load reranker first so we see the success log quickly (use app-level provider honoring settings)
            model_loaded = False
            try:
                _ = get_bge_reranker()
                model_loaded = True
            except Exception:
                model_loaded = False

            # Prime Redis connection with a short timeout
            try:
                redis = get_redis()
                import asyncio as _asyncio

                try:
                    await _asyncio.wait_for(redis.ping(), timeout=0.5)  # type: ignore[arg-type]
                except Exception:
                    pass
            except Exception:
                pass

            # Optional BM25 warmup (disabled by default to speed startup)
            # Enable with: WARM_BM25=1 WARM_BM25_MAX_DOCS=10000
            if os.getenv("WARM_BM25", "0") == "1":
                max_docs = int(os.getenv("WARM_BM25_MAX_DOCS", "10000"))
                for coll in ("blog_chunks_v3", "products_v3"):
                    try:
                        _ = BM25Index.for_collection(coll, max_docs=max_docs)
                    except Exception:
                        pass
        except Exception:
            model_loaded = False
        finally:
            try:
                _log.info(
                    "warmup_complete",
                    message=(
                        "collections and model warmed" if model_loaded else "collections warmed"
                    ),
                )
            except Exception:
                pass

    @app.on_event("startup")
    async def startup_warmup() -> None:
        # Fire-and-forget warmup so startup stays fast
        asyncio.create_task(_warmup_background())

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    # Prometheus metrics (guarded to avoid duplicate registration in tests)
    global REQ_LATENCY, CACHE_HITS, CACHE_MISSES, DENSE_TIME, BM25_TIME, RERANK_TIME  # type: ignore
    if "REQ_LATENCY" not in globals():
        REQ_LATENCY = Histogram(
            "search_request_latency_seconds",
            "Latency of /search requests",
            buckets=(0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10),
        )
    if "CACHE_HITS" not in globals():
        CACHE_HITS = Counter("search_cache_hits_total", "Total cache hits on /search")
    if "CACHE_MISSES" not in globals():
        CACHE_MISSES = Counter("search_cache_misses_total", "Total cache misses on /search")
    if "DENSE_TIME" not in globals():
        DENSE_TIME = Histogram(
            "search_dense_time_seconds",
            "Time spent in dense retrieval (Qdrant)",
            buckets=(0.01, 0.05, 0.1, 0.2, 0.5, 1, 2),
        )
    if "BM25_TIME" not in globals():
        BM25_TIME = Histogram(
            "search_bm25_time_seconds",
            "Time spent in BM25 indexing/search",
            buckets=(0.005, 0.01, 0.05, 0.1, 0.2, 0.5),
        )
    if "RERANK_TIME" not in globals():
        RERANK_TIME = Histogram(
            "search_rerank_time_seconds",
            "Time spent in cross-encoder reranking",
            buckets=(0.01, 0.05, 0.1, 0.2, 0.5, 1, 2),
        )

    @app.get("/metrics")
    def metrics() -> Response:
        data = generate_latest()
        return Response(content=data, media_type=CONTENT_TYPE_LATEST)

    # Simple in-memory TTL cache for search results
    _cache: Dict[str, Dict] = {}
    _cache_ttl_seconds = 3600

    def _make_cache_key(params: Dict[str, object]) -> str:
        blob = json.dumps(params, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @app.get("/search")
    async def search(
        response: Response,
        q: str = Query(..., description="query text"),
        collection: str = Query("blog_chunks_v3"),
        k: int = Query(50, ge=1, le=200),
        tag: Optional[str] = Query(None, description="optional tag filter contains"),
        rrf: bool = Query(True),
        rank_with_llm: bool = Query(False),
        mqe_variants: int = Query(6, ge=1, le=8, description="number of MQE variants"),
        alpha: float = Query(0.6, ge=0.0, le=1.0, description="hybrid weight for dense vs bm25"),
        rerank_k: int = Query(150, ge=0, le=500, description="top-N to cross-encode rerank"),
        timings: bool = Query(False, description="include per-stage timings in response"),
        # Product filters
        brand: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        price_min: Optional[float] = Query(None, ge=0),
        price_max: Optional[float] = Query(None, ge=0),
        sort: Optional[str] = Query(None, description="product sort: price_asc|price_desc"),
        # Diversification
        mmr: bool = Query(False),
        mmr_lambda: float = Query(0.7, ge=0.0, le=1.0),
    ) -> List[Dict]:
        _total_t0 = time.perf_counter()
        # Cache lookup (Redis)
        cache_version = os.getenv("SEARCH_CACHE_VERSION", "v1")
        cache_key = _make_cache_key(
            {
                "q": q,
                "collection": collection,
                "k": k,
                "tag": tag,
                "rrf": rrf,
                "rank_with_llm": rank_with_llm,
                "mqe_variants": mqe_variants,
                "alpha": alpha,
                "rerank_k": rerank_k,
                "brand": brand,
                "category": category,
                "price_min": price_min,
                "price_max": price_max,
                "sort": sort,
                "mmr": mmr,
                "mmr_lambda": mmr_lambda,
                "ver": cache_version,
            }
        )
        cache = Cache(namespace="search")
        ttl_seconds = int(os.getenv("SEARCH_CACHE_TTL", "3600"))
        cached = await cache.get_json(cache_key)
        if cached.hit and isinstance(cached.value, list):
            CACHE_HITS.inc()
            if timings:
                import json as _json

                response.headers["X-Stage-Timings"] = _json.dumps({"cached": True})
            try:
                import structlog as _structlog

                _structlog.get_logger().info(
                    "search_request",
                    cached=True,
                    query=q,
                    collection=collection,
                    k=k,
                    rerank_k=rerank_k,
                    mqe_variants=mqe_variants,
                    elapsed_ms=round((time.perf_counter() - _total_t0) * 1000.0, 2),
                )
            except Exception:
                pass
            return cached.value

        CACHE_MISSES.inc()

        with REQ_LATENCY.time():
            # Multi-query expansion
            t0 = time.perf_counter()
            variants = expand_query(q, max_variants=mqe_variants)
            # OpenAI query embeddings
            t1 = time.perf_counter()
            qvecs = embed_queries(variants)
            t2 = time.perf_counter()

        # Dense results from Qdrant
        dense = DenseRetriever()
        # Optional filters
        qfilter = None
        from qdrant_client.http import models as qm

        must: List[qm.Condition] = []
        should: List[qm.Condition] = []
        if tag:
            should.append(qm.FieldCondition(key="tags", match=qm.MatchText(text=str(tag))))
        if collection.startswith("products"):
            # Normalize input facets to be robust (match against normalized payload fields)
            norm_brand = brand.strip().lower() if isinstance(brand, str) else None
            norm_category = category.strip().lower() if isinstance(category, str) else None
            if norm_brand:
                # Exact match on normalized brand facet populated at ingestion time
                must.append(
                    qm.FieldCondition(key="brand_norm", match=qm.MatchValue(value=norm_brand))
                )
            if norm_category:
                # Exact match on normalized category facet
                must.append(
                    qm.FieldCondition(key="category_norm", match=qm.MatchValue(value=norm_category))
                )
            if price_min is not None or price_max is not None:
                rang = qm.Range(
                    gte=price_min if price_min is not None else None,
                    lte=price_max if price_max is not None else None,
                )
                must.append(qm.FieldCondition(key="price", range=rang))
        if must or should:
            qfilter = qm.Filter(must=must or None, should=should or None)
        # Over-retrieve per variant then merge (MMR-like via set union before scoring)
        dense_all = []
        seen = set()
        per_variant_k = min(200, max(k, 50))
        dense_start = time.perf_counter()
        for v in qvecs:
            with DENSE_TIME.time():
                res = dense.search(
                    collection=collection, query_vector=v, k=per_variant_k, filter_=qfilter
                )
            for r in res:
                if r.point_id not in seen:
                    dense_all.append(r)
                    seen.add(r.point_id)
        dense_end = time.perf_counter()

        # Full-corpus BM25 index (persistent, cached per collection)
        try:
            bm25_t0 = time.perf_counter()
            with BM25_TIME.time():
                bm25_index = BM25Index.for_collection(collection)
                lex = bm25_index.search(q, k=max(k, 100))
            bm25_t1 = time.perf_counter()
            base = weighted_hybrid(dense_all, lex, k=k, alpha=alpha)
        except Exception:
            # Fallback to candidate-corpus BM25 if index build fails
            corpus = []
            for r in dense_all:
                payload = r.payload or {}
                text = (payload.get("text") or payload.get("title") or "").strip()
                if text:
                    corpus.append((r.point_id, text, r.payload))
            if corpus:
                bm25_t0 = time.perf_counter()
                with BM25_TIME.time():
                    bm25 = BM25Retriever(corpus)
                    lex = bm25.search(q, k=len(corpus))
                bm25_t1 = time.perf_counter()
                base = weighted_hybrid(dense_all, lex, k=k, alpha=alpha)
            else:
                bm25_t0 = bm25_t1 = time.perf_counter()
                base = sorted(dense_all, key=lambda r: r.score, reverse=True)[:k]

        # Cross-encoder rerank top-N (configurable with safe cap)
        max_llm_judge_k = int(os.getenv("LLM_JUDGE_MAX_K", "30"))
        rerank_k = min(max(0, rerank_k), len(base), max_llm_judge_k)
        texts = [
            ((r.payload or {}).get("text") or (r.payload or {}).get("title") or "")[:1000]
            for r in base[:rerank_k]
        ]
        rerank_t0 = time.perf_counter()
        with RERANK_TIME.time():
            ce_scores = get_bge_reranker().rerank(q, texts)
        rerank_t1 = time.perf_counter()
        scored = list(zip(base[:rerank_k], ce_scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        # Merge with tail untouched, then take top-k
        reranked_base = [r for r, _ in scored] + base[rerank_k:]
        base = reranked_base

        # Optional MMR diversification on final selection
        # Source diversity gate first (promote underrepresented sources)
        try:
            min_sources = get_settings().retrieval.source_diversity_min
        except Exception:
            min_sources = 3

        def _source_key(payload: Dict[str, object] | None) -> str:
            if not payload:
                return "unknown"
            url = (payload.get("url") or "") if isinstance(payload.get("url"), str) else ""
            if url:
                try:
                    from urllib.parse import urlparse

                    host = urlparse(url).hostname or "unknown"
                    return host
                except Exception:
                    pass
            ext = (
                (payload.get("external_id") or "")
                if isinstance(payload.get("external_id"), str)
                else ""
            )
            if ext:
                parts = [p for p in ext.split("_") if p]
                return "_".join(parts[:2]) if parts else "unknown"
            src = (
                (payload.get("source") or "unknown")
                if isinstance(payload.get("source"), str)
                else "unknown"
            )
            return str(src)

        if min_sources and min_sources > 1 and base:
            selected: List[QueryResult] = []
            seen_sources: Dict[str, int] = {}
            remaining = base[:]
            # First pass: pick items that increase diversity
            for r in base:
                sk = _source_key(r.payload)
                if seen_sources.get(sk, 0) == 0 and len(seen_sources) < min_sources:
                    selected.append(r)
                    seen_sources[sk] = 1
            # Fill up to k preserving original order, skipping already selected ids
            selected_ids = {r.point_id for r in selected}
            for r in remaining:
                if len(selected) >= max(1, k):
                    break
                if r.point_id in selected_ids:
                    continue
                selected.append(r)
            base = selected

        if mmr:
            from app.retrieval.rrf_weighted import mmr_diversify

            base = mmr_diversify(base, k=k, lambda_param=mmr_lambda)
        else:
            base = base[:k]

        # Product sort options
        if collection.startswith("products") and sort:
            key = sort.strip().lower()
            reverse = key == "price_desc"
            if key in {"price_asc", "price_desc"}:

                def _price_of(r: QueryResult) -> float:
                    try:
                        p = (r.payload or {}).get("price")
                        return (
                            float(p)
                            if p is not None
                            else float("inf") if not reverse else float("-inf")
                        )
                    except Exception:
                        return float("inf") if not reverse else float("-inf")

                base.sort(key=_price_of, reverse=reverse)

        # Exact facet filtering and light dedup for products
        if collection.startswith("products"):
            norm_brand = brand.strip().lower() if isinstance(brand, str) else None
            norm_category = category.strip().lower() if isinstance(category, str) else None
            if norm_brand:
                base = [
                    r
                    for r in base
                    if str((r.payload or {}).get("brand", "")).strip().lower() == norm_brand
                ]
            if norm_category:
                base = [
                    r
                    for r in base
                    if str((r.payload or {}).get("category", "")).strip().lower() == norm_category
                ]
            # Deduplicate by external_id (fallback to id) preserving order
            seen_ext: set = set()
            deduped: List[QueryResult] = []
            for r in base:
                ext = str((r.payload or {}).get("external_id") or r.point_id)
                if ext in seen_ext:
                    continue
                seen_ext.add(ext)
                deduped.append(r)
            base = deduped[:k]

        if not rank_with_llm:
            results = base
        else:
            client = LLMClient(api_key=settings.openai.api_key, model="gpt-4o-mini")
            ranker = LLMJudgeReranker(client)
            cand = [
                RankedDoc(
                    point_id=r.point_id,
                    score=r.score,
                    text=((r.payload or {}).get("text") or (r.payload or {}).get("title") or "")[
                        :500
                    ],
                    payload=r.payload,
                )
                for r in base
            ]
            reranked = ranker.rerank(q, cand, max_docs=min(k, 10))
            id2payload = {str(r.point_id): r.payload for r in base}
            results = [
                {
                    "id": d.point_id,
                    "score": d.score,
                    "payload": id2payload.get(str(d.point_id)),
                }
                for d in reranked
            ]
            return results

        items = [{"id": r.point_id, "score": r.score, "payload": r.payload} for r in results]
        # Save to Redis cache
        await cache.set_json(cache_key, items, ttl_seconds=ttl_seconds)

        if timings:
            import json as _json

            timings_obj = {
                "mqe_ms": round((t1 - t0) * 1000.0, 3),
                "embed_ms": round((t2 - t1) * 1000.0, 3),
                "dense_ms": round((dense_end - dense_start) * 1000.0, 3),
                "bm25_ms": round((bm25_t1 - bm25_t0) * 1000.0, 3),
                "rerank_ms": round((rerank_t1 - rerank_t0) * 1000.0, 3),
            }
            response.headers["X-Stage-Timings"] = _json.dumps(timings_obj)
        try:
            import structlog as _structlog

            _structlog.get_logger().info(
                "search_request",
                cached=False,
                query=q,
                collection=collection,
                k=k,
                rerank_k=rerank_k,
                mqe_variants=mqe_variants,
                chunks=len(items),
                elapsed_ms=round((time.perf_counter() - _total_t0) * 1000.0, 2),
                timings=timings_obj if timings else None,
            )
        except Exception:
            pass
        return items

    @app.post("/admin/rebuild_bm25")
    async def rebuild_bm25(collection: Optional[str] = Query(None)) -> Dict[str, str]:
        """Rebuild BM25 index cache for a collection or all default collections."""
        # Clear cached BM25 indices and rebuild in background
        try:
            BM25Index.for_collection.cache_clear()  # type: ignore[attr-defined]
        except Exception:
            pass

        async def _rebuild() -> None:
            targets = [collection] if collection else ["blog_chunks_v3", "products_v3"]
            for coll in targets:
                try:
                    _ = BM25Index.for_collection(coll)
                except Exception:
                    pass

        asyncio.create_task(_rebuild())
        return {"status": "started", "collection": collection or "all"}

    @app.post("/orchestrate")
    async def orchestrate(
        response: Response,
        q: str = Query(..., description="query text"),
        session_context: Optional[str] = Query(None, description="JSON session context"),
        timings: bool = Query(False, description="include per-stage timings in response"),
    ) -> Dict[str, Any]:
        """LLM-planned retrieval orchestration endpoint.

        Uses Query Analyzer and Retrieval Planner agents to dynamically determine
        optimal retrieval parameters and execute the search.
        """
        # Initialize agents if OpenAI key is available
        if not settings.openai.api_key:
            return {
                "error": "OpenAI API key required for orchestration",
                "fallback": "Use /search endpoint with manual parameters",
            }

        try:
            # Parse session context
            ctx = {}
            if session_context:
                try:
                    ctx = json.loads(session_context)
                except json.JSONDecodeError:
                    pass

            # Initialize LLM client and agents
            llm_client = LLMClient(
                api_key=settings.openai.api_key,
                model="gpt-4o-mini",
                request_timeout_seconds=settings.openai.timeout_seconds,
            )
            prompt_renderer = PromptRenderer(domain=settings.domain)

            query_analyzer = QueryAnalyzer(llm_client, prompt_renderer)
            retrieval_planner = RetrievalPlanner(llm_client, prompt_renderer)

            # Step 1: Analyze query
            collections = ["blog_chunks_v3", "products_v3"]
            analysis = query_analyzer.analyze(q, collections, ctx)

            # Step 2: Plan retrieval strategy
            collection_capabilities = {
                "blog_chunks_v3": {
                    "supports_filters": ["tag"],
                    "supports_sort": False,
                    "content_type": "blog",
                },
                "products_v3": {
                    "supports_filters": ["brand", "category", "price_min", "price_max"],
                    "supports_sort": ["price_asc", "price_desc"],
                    "content_type": "product",
                },
            }

            default_params = {
                "k": settings.retrieval.default_k,
                "alpha": 0.6,
                "rerank_k": 150,
                "mmr": False,
                "mmr_lambda": 0.7,
                "mqe_variants": 6,
            }

            plan = retrieval_planner.plan(
                analysis, collections, collection_capabilities, default_params
            )

            # Step 3: Execute planned retrieval
            # Extract parameters from plan
            collection = plan.collection
            k = plan.parameters.get("k", settings.retrieval.default_k)
            alpha = plan.parameters.get("alpha", 0.6)
            rerank_k = plan.parameters.get("rerank_k", 150)
            mmr = plan.parameters.get("mmr", False)
            mmr_lambda = plan.parameters.get("mmr_lambda", 0.7)
            mqe_variants = plan.parameters.get("mqe_variants", 6)

            # Extract filters
            brand = plan.filters.get("brand")
            category = plan.filters.get("category")
            price_min = plan.filters.get("price_min")
            price_max = plan.filters.get("price_max")
            sort = plan.sort

            # Call the existing search endpoint logic
            # We'll reuse the search logic by calling it internally
            search_params = {
                "q": q,
                "collection": collection,
                "k": k,
                "alpha": alpha,
                "rerank_k": rerank_k,
                "mmr": mmr,
                "mmr_lambda": mmr_lambda,
                "mqe_variants": mqe_variants,
                "brand": brand,
                "category": category,
                "price_min": price_min,
                "price_max": price_max,
                "sort": sort,
                "timings": timings,
            }

            # Remove None values
            search_params = {k: v for k, v in search_params.items() if v is not None}

            # Execute search (we'll need to call the search function directly)
            # For now, return the plan and parameters
            return {
                "query_analysis": {
                    "intent": analysis.intent,
                    "entities": analysis.entities,
                    "complexity": analysis.complexity,
                    "domain": analysis.domain,
                    "reasoning": analysis.reasoning,
                },
                "retrieval_plan": {
                    "collection": plan.collection,
                    "methods": plan.methods,
                    "parameters": plan.parameters,
                    "filters": plan.filters,
                    "sort": plan.sort,
                    "reasoning": plan.reasoning,
                },
                "search_parameters": search_params,
                "message": "Use /search endpoint with the provided parameters for execution",
            }

        except Exception as exc:
            return {
                "error": f"Orchestration failed: {str(exc)}",
                "fallback": "Use /search endpoint with manual parameters",
            }

    # Chat endpoint backed by AgentInterface orchestrator
    @app.post("/chat")
    async def chat(req: ChatRequest) -> Dict[str, Any]:
        if not settings.openai.api_key:
            return {
                "error": "OpenAI API key required",
                "fallback": "Set OPENAI_API_KEY to enable /chat",
            }

        llm_client = LLMClient(
            api_key=settings.openai.api_key,
            model="gpt-4o-mini",
            request_timeout_seconds=settings.openai.timeout_seconds,
        )
        prompt_renderer = PromptRenderer(domain=settings.domain)
        orchestrator = AgentInterface(
            llm_client=llm_client,
            prompt_renderer=prompt_renderer,
            reranker_provider=get_bge_reranker,
        )
        import time as _time

        _t0 = _time.perf_counter()
        out = orchestrator.run(
            user_query=req.query,
            conversation_history=req.history or [],
            domain=settings.domain,
            options=OrchestratorOptions(
                force_quality_path=req.force_quality_path,
                max_context_tokens=req.max_context_tokens,
            ),
        )
        _t1 = _time.perf_counter()

        import structlog as _structlog

        _log = _structlog.get_logger()
        diag = out.get("diagnostics", {})
        _log.info(
            "chat_request",
            query=req.query,
            elapsed_ms=round((_t1 - _t0) * 1000.0, 2),
            path=diag.get("path_taken"),
            intent=diag.get("intent"),
            complexity=diag.get("complexity_score"),
            chosen_style=diag.get("chosen_style"),
            retrieval_strategy=diag.get("retrieval_strategy"),
            chunks_retrieved=diag.get("chunks_retrieved"),
            chunks_used=diag.get("chunks_used"),
        )
        return out

    return app


app = create_app()
