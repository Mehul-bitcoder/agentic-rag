#!/usr/bin/env python3
"""Golden-set metrics: exact NDCG@k and MRR across a small set.

Lightweight implementation without extra dependencies.
"""
from __future__ import annotations

from typing import List, Dict, Tuple

from fastapi.testclient import TestClient
from app.api.main import create_app


GOLDEN: List[Dict] = [
    {
        "q": "kitchen design ideas",
        "collection": "blog_chunks_v3",
        "must_terms": ["kitchen", "design", "ideas"],
    },
    {
        "q": "minimalist living room",
        "collection": "blog_chunks_v3",
        "must_terms": ["minimalist", "living", "room"],
    },
    {
        "q": "modern sofa",
        "collection": "products_v3",
        "must_terms": ["sofa"],
    },
    {"q": "chandelier", "collection": "products_v3", "must_terms": ["chandelier"]},
]


def _binary_relevance(results: List[Dict], must_terms: List[str], k: int) -> List[int]:
    rels: List[int] = []
    for item in results[:k]:
        title = ((item.get("payload") or {}).get("title") or "").lower()
        text = ((item.get("payload") or {}).get("text") or "").lower()
        ok = any(t in title or t in text for t in must_terms)
        rels.append(1 if ok else 0)
    return rels


def _dcg(rels: List[int]) -> float:
    import math

    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels))


def _ndcg_at_k(results: List[Dict], must_terms: List[str], k: int = 10) -> float:
    rels = _binary_relevance(results, must_terms, k)
    if not rels:
        return 0.0
    dcg = _dcg(rels)
    ideal = sorted(rels, reverse=True)
    idcg = _dcg(ideal)
    return 0.0 if idcg <= 0.0 else dcg / idcg


def _mrr(results: List[Dict], must_terms: List[str], k: int = 10) -> float:
    rels = _binary_relevance(results, must_terms, k)
    for idx, rel in enumerate(rels, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def test_golden_metrics():
    app = create_app()
    client = TestClient(app)

    ndcg_scores: List[float] = []
    mrr_scores: List[float] = []
    for g in GOLDEN:
        r = client.get("/search", params={"q": g["q"], "collection": g["collection"], "k": 10})
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list)
        ndcg_scores.append(_ndcg_at_k(items, g["must_terms"], k=10))
        mrr_scores.append(_mrr(items, g["must_terms"], k=10))

    # Conservative thresholds; tune upward as quality improves
    avg_ndcg = sum(ndcg_scores) / max(1, len(ndcg_scores))
    avg_mrr = sum(mrr_scores) / max(1, len(mrr_scores))

    assert avg_ndcg >= 0.25, f"avg NDCG too low: {avg_ndcg:.3f}"
    assert avg_mrr >= 0.15, f"avg MRR too low: {avg_mrr:.3f}"
