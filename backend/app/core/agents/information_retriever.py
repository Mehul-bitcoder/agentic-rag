from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Callable
import os

from app.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    BM25Index,
    QueryResult,
)
from app.retrieval.rrf_weighted import weighted_hybrid, mmr_diversify
from app.retrieval.openai_embed import embed_queries
from app.retrieval.bge_reranker import BGEReranker


@dataclass(frozen=True)
class RetrievalDiagnostics:
    total_hits: int
    unique_hits: int
    queries_executed: int
    zero_result_queries: List[str]


@dataclass(frozen=True)
class RetrievedItem:
    id: str
    score: float
    payload: Dict[str, Any]


class InformationRetriever:
    """Executes retrieval using provided strategy and queries.

    This wraps the existing retrieval engines (Dense, BM25, Hybrid) and optional reranking/diversification.
    """

    def __init__(self, reranker_provider: Optional[Callable[[], BGEReranker]] = None) -> None:
        self._dense = DenseRetriever()
        self._reranker = None  # Lazy init BGE reranker when needed
        self._reranker_provider = reranker_provider

    def _ensure_bge(self) -> BGEReranker:
        if self._reranker is None:
            self._reranker = (
                self._reranker_provider() if self._reranker_provider is not None else BGEReranker()
            )
        return self._reranker

    def _matches_filters(
        self, payload: Optional[Dict[str, Any]], filters: Optional[Dict[str, Any]]
    ) -> bool:
        """Check if a payload matches the given filters."""
        if not filters or not payload:
            return True

        # Check brand filter
        if isinstance(filters.get("brand"), str):
            brand_norm = payload.get("brand_norm", "").lower().strip()
            if brand_norm != filters["brand"].lower().strip():
                return False

        # Check category filters
        categories = filters.get("categories")
        if isinstance(categories, list) and categories:
            category_norm = payload.get("category_norm", "").lower().strip()
            if category_norm not in [cat.lower().strip() for cat in categories]:
                return False
        elif isinstance(filters.get("category"), str):
            category_norm = payload.get("category_norm", "").lower().strip()
            if category_norm != filters["category"].lower().strip():
                return False

        # Check price filters
        price = payload.get("price")
        if price is not None:
            price_min = filters.get("price_min")
            price_max = filters.get("price_max")
            if price_min is not None and price < price_min:
                return False
            if price_max is not None and price > price_max:
                return False

        return True

    def retrieve(
        self,
        *,
        collection: str,
        queries: List[str],
        k: int = 20,
        alpha: float = 0.6,
        rerank_k: int = 0,
        mmr: bool = False,
        mmr_lambda: float = 0.7,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Prepare optional Qdrant filter
        qfilter = None
        if filters:
            try:
                from qdrant_client.http import models as qm

                must: List[qm.Condition] = []
                if isinstance(filters.get("tag"), str):
                    must.append(
                        qm.FieldCondition(key="tags", match=qm.MatchText(text=str(filters["tag"])))
                    )
                if collection.startswith("products"):
                    brand = filters.get("brand")
                    category = filters.get("category")
                    categories = filters.get("categories")  # Support multiple categories
                    price_min = filters.get("price_min")
                    price_max = filters.get("price_max")
                    if isinstance(brand, str) and brand:
                        must.append(
                            qm.FieldCondition(
                                key="brand_norm", match=qm.MatchValue(value=brand.strip().lower())
                            )
                        )
                    # Handle both single category and multiple categories
                    if isinstance(category, str) and category:
                        must.append(
                            qm.FieldCondition(
                                key="category_norm",
                                match=qm.MatchValue(value=category.strip().lower()),
                            )
                        )
                    elif isinstance(categories, list) and categories:
                        # Use 'should' for OR logic when multiple categories
                        category_conditions = [
                            qm.FieldCondition(
                                key="category_norm",
                                match=qm.MatchValue(value=cat.strip().lower()),
                            )
                            for cat in categories
                            if isinstance(cat, str) and cat.strip()
                        ]
                        if category_conditions:
                            must.append(qm.Filter(should=category_conditions))
                    if price_min is not None or price_max is not None:
                        rang = qm.Range(
                            gte=price_min if price_min is not None else None,
                            lte=price_max if price_max is not None else None,
                        )
                        must.append(qm.FieldCondition(key="price", range=rang))
                if must:
                    qfilter = qm.Filter(must=must)
            except Exception:
                qfilter = None

        # Smart retrieval strategy based on filters
        dense_all: List[QueryResult] = []
        seen = set()

        # If we have filters, use dense search first (native filtering)
        if qfilter is not None:
            try:
                qvecs = embed_queries(queries[:2])  # cap variants
                dense = DenseRetriever()
                per_variant_k = min(50, max(k, 30))
                for v in qvecs:
                    res = dense.search(
                        collection=collection, query_vector=v, k=per_variant_k, filter_=qfilter
                    )
                    for r in res:
                        if r.point_id not in seen:
                            dense_all.append(r)
                            seen.add(r.point_id)
                fused = sorted(dense_all, key=lambda r: r.score, reverse=True)[
                    : max(k, rerank_k or k)
                ]
            except Exception:
                fused = []
        else:
            # No filters: use BM25-first approach for better lexical matching
            try:
                bm25_index = BM25Index.for_collection(collection)
                combined: List[QueryResult] = []
                for q in queries:
                    if not q:
                        continue
                    lex = bm25_index.search(q, k=max(k, 100))
                    for r in lex:
                        if r.point_id not in seen:
                            combined.append(r)
                            seen.add(r.point_id)
                fused = sorted(combined, key=lambda r: r.score, reverse=True)[
                    : max(k, rerank_k or k)
                ]
            except Exception:
                fused = []

        # Optional rerank
        if rerank_k and rerank_k > 0:
            cap = int(os.getenv("LLM_JUDGE_MAX_K", "30"))
            take = min(rerank_k, cap, len(fused))
            texts = [
                ((r.payload or {}).get("text") or (r.payload or {}).get("title") or "")[:1000]
                for r in fused[:take]
            ]
            ce_scores = self._ensure_bge().rerank(queries[0] if queries else "", texts)
            scored = list(zip(fused[:take], ce_scores))
            scored.sort(key=lambda x: x[1], reverse=True)
            fused = [r for r, _ in scored] + fused[take:]

        # Optional diversification
        if mmr:
            fused = mmr_diversify(fused, k=k, lambda_param=mmr_lambda)
        else:
            fused = fused[:k]

        items = [
            RetrievedItem(id=str(r.point_id), score=float(r.score), payload=r.payload or {})
            for r in fused
        ]
        diagnostics = RetrievalDiagnostics(
            total_hits=len(dense_all),
            unique_hits=len({r.point_id for r in dense_all}),
            queries_executed=len(queries),
            zero_result_queries=[q for q in queries if not q],
        )
        return {
            "retrieved": [item.__dict__ for item in items],
            "diagnostics": diagnostics.__dict__,
        }
