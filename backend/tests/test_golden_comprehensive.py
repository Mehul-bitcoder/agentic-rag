#!/usr/bin/env python3
"""Enhanced Golden-set metrics: NDCG@k and MRR with comprehensive query set.

Supports both offline and online modes, domain-specific thresholds, and CI quality gates.
"""
from __future__ import annotations

import os
import yaml
from pathlib import Path
from typing import List, Dict, Tuple, Any

from fastapi.testclient import TestClient
from app.api.main import create_app


def load_golden_queries() -> Dict[str, Any]:
    """Load golden queries from YAML file."""
    golden_path = Path(__file__).parent / "golden" / "queries.yaml"
    with golden_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _binary_relevance(results: List[Dict], must_terms: List[str], k: int) -> List[int]:
    """Calculate binary relevance scores for results."""
    rels: List[int] = []
    for item in results[:k]:
        title = ((item.get("payload") or {}).get("title") or "").lower()
        text = ((item.get("payload") or {}).get("text") or "").lower()
        ok = any(t in title or t in text for t in must_terms)
        rels.append(1 if ok else 0)
    return rels


def _dcg(rels: List[int]) -> float:
    """Calculate Discounted Cumulative Gain."""
    import math

    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels))


def _ndcg_at_k(results: List[Dict], must_terms: List[str], k: int = 10) -> float:
    """Calculate Normalized Discounted Cumulative Gain at k."""
    rels = _binary_relevance(results, must_terms, k)
    if not rels:
        return 0.0
    dcg = _dcg(rels)
    ideal = sorted(rels, reverse=True)
    idcg = _dcg(ideal)
    return 0.0 if idcg <= 0.0 else dcg / idcg


def _mrr(results: List[Dict], must_terms: List[str], k: int = 10) -> float:
    """Calculate Mean Reciprocal Rank."""
    rels = _binary_relevance(results, must_terms, k)
    for idx, rel in enumerate(rels, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def test_golden_metrics_comprehensive():
    """Comprehensive golden metrics test with domain-specific thresholds."""
    golden_data = load_golden_queries()
    quality_gates = golden_data["quality_gates"]

    app = create_app()
    client = TestClient(app)

    # Track metrics by domain and complexity
    domain_metrics: Dict[str, List[Tuple[float, float]]] = {}
    complexity_metrics: Dict[str, List[Tuple[float, float]]] = {}
    all_ndcg_scores: List[float] = []
    all_mrr_scores: List[float] = []

    # Test blog queries
    for query_data in golden_data["blog_queries"]:
        r = client.get(
            "/search",
            params={"q": query_data["query"], "collection": query_data["collection"], "k": 10},
        )
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list)

        ndcg = _ndcg_at_k(items, query_data["must_terms"], k=10)
        mrr = _mrr(items, query_data["must_terms"], k=10)

        domain = query_data["domain"]
        complexity = query_data["complexity"]

        if domain not in domain_metrics:
            domain_metrics[domain] = []
        if complexity not in complexity_metrics:
            complexity_metrics[complexity] = []

        domain_metrics[domain].append((ndcg, mrr))
        complexity_metrics[complexity].append((ndcg, mrr))
        all_ndcg_scores.append(ndcg)
        all_mrr_scores.append(mrr)

    # Test product queries
    for query_data in golden_data["product_queries"]:
        r = client.get(
            "/search",
            params={"q": query_data["query"], "collection": query_data["collection"], "k": 10},
        )
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list)

        ndcg = _ndcg_at_k(items, query_data["must_terms"], k=10)
        mrr = _mrr(items, query_data["must_terms"], k=10)

        domain = query_data["domain"]
        complexity = query_data["complexity"]

        if domain not in domain_metrics:
            domain_metrics[domain] = []
        if complexity not in complexity_metrics:
            complexity_metrics[complexity] = []

        domain_metrics[domain].append((ndcg, mrr))
        complexity_metrics[complexity].append((ndcg, mrr))
        all_ndcg_scores.append(ndcg)
        all_mrr_scores.append(mrr)

    # Test mixed queries
    for query_data in golden_data["mixed_queries"]:
        r = client.get(
            "/search",
            params={"q": query_data["query"], "collection": query_data["collection"], "k": 10},
        )
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list)

        ndcg = _ndcg_at_k(items, query_data["must_terms"], k=10)
        mrr = _mrr(items, query_data["must_terms"], k=10)

        domain = query_data["domain"]
        complexity = query_data["complexity"]

        if domain not in domain_metrics:
            domain_metrics[domain] = []
        if complexity not in complexity_metrics:
            complexity_metrics[complexity] = []

        domain_metrics[domain].append((ndcg, mrr))
        complexity_metrics[complexity].append((ndcg, mrr))
        all_ndcg_scores.append(ndcg)
        all_mrr_scores.append(mrr)

    # Test complex queries
    for query_data in golden_data["complex_queries"]:
        r = client.get(
            "/search",
            params={"q": query_data["query"], "collection": query_data["collection"], "k": 10},
        )
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list)

        ndcg = _ndcg_at_k(items, query_data["must_terms"], k=10)
        mrr = _mrr(items, query_data["must_terms"], k=10)

        domain = query_data["domain"]
        complexity = query_data["complexity"]

        if domain not in domain_metrics:
            domain_metrics[domain] = []
        if complexity not in complexity_metrics:
            complexity_metrics[complexity] = []

        domain_metrics[domain].append((ndcg, mrr))
        complexity_metrics[complexity].append((ndcg, mrr))
        all_ndcg_scores.append(ndcg)
        all_mrr_scores.append(mrr)

    # Calculate overall metrics
    avg_ndcg = sum(all_ndcg_scores) / max(1, len(all_ndcg_scores))
    avg_mrr = sum(all_mrr_scores) / max(1, len(all_mrr_scores))

    # Overall quality gates
    overall_threshold_ndcg = quality_gates["ndcg_at_10"]["threshold"]
    overall_threshold_mrr = quality_gates["mrr_at_10"]["threshold"]

    print(f"Overall Metrics:")
    print(f"  Average NDCG@10: {avg_ndcg:.3f} (threshold: {overall_threshold_ndcg})")
    print(f"  Average MRR@10: {avg_mrr:.3f} (threshold: {overall_threshold_mrr})")

    # Domain-specific quality gates
    domain_thresholds = quality_gates["domain_specific"]
    for domain, metrics in domain_metrics.items():
        if domain in domain_thresholds:
            domain_ndcg = sum(ndcg for ndcg, _ in metrics) / max(1, len(metrics))
            domain_mrr = sum(mrr for _, mrr in metrics) / max(1, len(metrics))

            threshold_ndcg = domain_thresholds[domain]["ndcg_threshold"]
            threshold_mrr = domain_thresholds[domain]["mrr_threshold"]

            print(f"{domain.capitalize()} Domain Metrics:")
            print(f"  Average NDCG@10: {domain_ndcg:.3f} (threshold: {threshold_ndcg})")
            print(f"  Average MRR@10: {domain_mrr:.3f} (threshold: {threshold_mrr})")

            assert domain_ndcg >= threshold_ndcg, f"{domain} domain NDCG too low: {domain_ndcg:.3f}"
            assert domain_mrr >= threshold_mrr, f"{domain} domain MRR too low: {domain_mrr:.3f}"

    # Complexity-specific quality gates
    complexity_thresholds = quality_gates["complexity_specific"]
    for complexity, metrics in complexity_metrics.items():
        if complexity in complexity_thresholds:
            complexity_ndcg = sum(ndcg for ndcg, _ in metrics) / max(1, len(metrics))
            complexity_mrr = sum(mrr for _, mrr in metrics) / max(1, len(metrics))

            threshold_ndcg = complexity_thresholds[complexity]["ndcg_threshold"]
            threshold_mrr = complexity_thresholds[complexity]["mrr_threshold"]

            print(f"{complexity.capitalize()} Complexity Metrics:")
            print(f"  Average NDCG@10: {complexity_ndcg:.3f} (threshold: {threshold_ndcg})")
            print(f"  Average MRR@10: {complexity_mrr:.3f} (threshold: {threshold_mrr})")

            assert (
                complexity_ndcg >= threshold_ndcg
            ), f"{complexity} complexity NDCG too low: {complexity_ndcg:.3f}"
            assert (
                complexity_mrr >= threshold_mrr
            ), f"{complexity} complexity MRR too low: {complexity_mrr:.3f}"

    # Overall assertions
    assert avg_ndcg >= overall_threshold_ndcg, f"Overall NDCG too low: {avg_ndcg:.3f}"
    assert avg_mrr >= overall_threshold_mrr, f"Overall MRR too low: {avg_mrr:.3f}"


def test_orchestrate_endpoint():
    """Test the orchestrate endpoint with golden queries."""
    app = create_app()
    client = TestClient(app)

    # Test orchestrate endpoint with a sample query
    test_query = "modern kitchen design ideas"

    r = client.post("/orchestrate", params={"q": test_query})

    if r.status_code == 200:
        response = r.json()

        # Check if orchestration succeeded or fell back gracefully
        if "error" in response:
            # Expected in offline mode without OpenAI key
            assert "fallback" in response
            print(f"Orchestration fallback (expected in offline mode): {response['error']}")
        else:
            # Should have analysis and plan
            assert "query_analysis" in response
            assert "retrieval_plan" in response
            assert "search_parameters" in response

            analysis = response["query_analysis"]
            plan = response["retrieval_plan"]

            # Basic validation of analysis structure
            assert "intent" in analysis
            assert "entities" in analysis
            assert "complexity" in analysis
            assert "domain" in analysis
            assert "reasoning" in analysis

            # Basic validation of plan structure
            assert "collection" in plan
            assert "methods" in plan
            assert "parameters" in plan
            assert "filters" in plan
            assert "reasoning" in plan

            print(f"Orchestration successful:")
            print(f"  Intent: {analysis['intent']}")
            print(f"  Domain: {analysis['domain']}")
            print(f"  Complexity: {analysis['complexity']}")
            print(f"  Collection: {plan['collection']}")
            print(f"  Methods: {plan['methods']}")
    else:
        # Should not fail completely
        assert r.status_code < 500, f"Orchestrate endpoint failed with status {r.status_code}"


def test_offline_mode_compatibility():
    """Test that the system works in offline mode."""
    # This test should pass even without OpenAI API key
    app = create_app()
    client = TestClient(app)

    # Test basic search functionality
    r = client.get("/search", params={"q": "test query", "collection": "blog_chunks_v3", "k": 5})
    assert r.status_code == 200
    items = r.json()
    assert isinstance(items, list)

    # Test orchestrate endpoint fallback
    r = client.post("/orchestrate", params={"q": "test query"})
    assert r.status_code == 200
    response = r.json()

    # Should either work or gracefully fall back
    if "error" in response:
        assert "fallback" in response
        print("Offline mode fallback working correctly")
    else:
        print("Online mode orchestration working correctly")


if __name__ == "__main__":
    # Run tests
    test_golden_metrics_comprehensive()
    test_orchestrate_endpoint()
    test_offline_mode_compatibility()
    print("All golden metrics tests passed!")
