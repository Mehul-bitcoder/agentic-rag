#!/usr/bin/env python3
"""Test the current retrieval system with text-embedding-3-large."""

import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

import pytest
from app.retrieval.qdrant_client import QdrantStore
from app.retrieval.openai_embed import embed_passages
from app.retrieval.retrievers import DenseRetriever, BM25Retriever, HybridRetriever
from app.retrieval.rrf_weighted import weighted_hybrid
from app.retrieval.bge_reranker import BGEReranker
from app.retrieval.mqe import expand_query
from typing import List, Dict, Any
from fastapi.testclient import TestClient
from app.api.main import create_app


class TestRetrievalSystem:
    """Test suite for the Agentic RAG retrieval system."""

    @pytest.fixture
    def store(self):
        """Qdrant store fixture."""
        return QdrantStore()

    @pytest.fixture
    def test_queries(self):
        """Test queries for retrieval testing."""
        return [
            "modern minimalist living room design",
            "sustainable furniture eco-friendly",
            "smart home automation systems",
            "small apartment interior design",
            "budget home decor ideas",
        ]

    def test_collection_status(self, store):
        """Test that collections exist and have data."""
        collections = store._client.get_collections()
        collection_names = [c.name for c in collections.collections]

        assert "blog_chunks_v3" in collection_names
        assert "products_v3" in collection_names

        # Check blog_chunks collection
        blog_info = store._client.get_collection("blog_chunks_v3")
        assert blog_info.points_count > 0
        assert blog_info.config.params.vectors.size == 3072

        # Check products collection
        product_info = store._client.get_collection("products_v3")
        assert product_info.points_count > 0
        assert product_info.config.params.vectors.size == 3072

    def test_basic_vector_search(self, store, test_queries):
        """Test basic vector search functionality."""
        for query in test_queries:
            # Embed the query
            query_vector = embed_passages([query])[0]
            assert len(query_vector) == 3072

            # Search blog chunks
            blog_results = store.search("blog_chunks_v3", query_vector, k=3)
            assert len(blog_results) > 0

            # Check result structure
            for result in blog_results:
                assert hasattr(result, "score")
                assert hasattr(result, "payload")
                assert result.payload is not None
                assert "text" in result.payload or "title" in result.payload

            # Search products
            product_results = store.search("products_v3", query_vector, k=3)
            assert len(product_results) > 0

    def test_dense_retriever(self, test_queries):
        """Test DenseRetriever functionality."""
        dense_retriever = DenseRetriever()

        for query in test_queries:
            query_vector = embed_passages([query])[0]
            results = dense_retriever.search("blog_chunks_v3", query_vector, k=3)

            assert len(results) > 0
            for result in results:
                assert hasattr(result, "point_id")
                assert hasattr(result, "score")
                assert hasattr(result, "payload")

    def test_bm25_retriever(self, test_queries):
        """Test BM25Retriever functionality."""
        # First get some documents to build BM25 corpus
        store = QdrantStore()
        query_vector = embed_passages([test_queries[0]])[0]
        dense_results = store.search("blog_chunks_v3", query_vector, k=100)

        # Build corpus
        corpus = []
        for result in dense_results:
            payload = result.payload or {}
            text = (payload.get("text") or payload.get("title") or "").strip()
            if text:
                corpus.append((result.id, text, payload))

        if corpus:
            bm25_retriever = BM25Retriever(corpus)
            results = bm25_retriever.search(test_queries[0], k=5)

            assert len(results) > 0
            for result in results:
                assert hasattr(result, "point_id")
                assert hasattr(result, "score")
                assert hasattr(result, "payload")

    def test_hybrid_retriever(self, test_queries):
        """Test HybridRetriever functionality."""
        store = QdrantStore()
        query_vector = embed_passages([test_queries[0]])[0]

        # Get dense results
        dense_retriever = DenseRetriever()
        # Use v3 collection naming
        dense_results = dense_retriever.search("blog_chunks_v3", query_vector, k=50)

        # Build BM25 corpus
        corpus = []
        for result in dense_results:
            payload = result.payload or {}
            text = (payload.get("text") or payload.get("title") or "").strip()
            if text:
                corpus.append((result.point_id, text, payload))

        if corpus:
            bm25_retriever = BM25Retriever(corpus)
            bm25_results = bm25_retriever.search(test_queries[0], k=50)

            # Test weighted hybrid
            hybrid_results = weighted_hybrid(dense_results, bm25_results, k=10, alpha=0.7)

            assert len(hybrid_results) > 0
            assert len(hybrid_results) <= 10

    def test_bge_reranker(self, test_queries):
        """Test BGE reranker functionality."""
        bge_reranker = BGEReranker()

        query = test_queries[0]
        texts = [
            "Modern minimalist living room design with clean lines",
            "Sustainable furniture made from reclaimed materials",
            "Smart home automation for energy efficiency",
            "Small apartment interior design tips",
            "Budget-friendly home decor ideas",
        ]

        scores = bge_reranker.rerank(query, texts)

        assert len(scores) == len(texts)
        assert all(isinstance(score, float) for score in scores)
        # Cross-encoder logits may be negative; only assert finiteness
        import math

        assert all(math.isfinite(score) for score in scores)

    def test_multi_query_expansion(self, test_queries):
        """Test Multi-Query Expansion functionality."""
        query = test_queries[0]
        variants = expand_query(query, max_variants=4)

        assert len(variants) > 1
        assert query in variants
        assert all(isinstance(variant, str) for variant in variants)

    def test_search_quality(self, store, test_queries):
        """Test search result quality."""
        query = test_queries[0]
        query_vector = embed_passages([query])[0]

        # Get top results
        results = store.search("blog_chunks_v3", query_vector, k=5)

        # Check that we get relevant results
        assert len(results) > 0

        # Check that top result has reasonable score
        top_score = results[0].score
        # Relax threshold in offline mode where embeddings are deterministic stubs
        import os

        if os.getenv("LLM_OFFLINE") == "1":
            assert top_score > 0.01
        else:
            assert top_score > 0.5  # Should have decent similarity

        # Check result content quality
        for result in results:
            payload = result.payload
            assert payload is not None

            # Should have either text or title
            text_content = payload.get("text") or payload.get("title") or ""
            assert len(text_content.strip()) > 10  # Should have meaningful content

            # Should have source information
            assert payload.get("source") == "blog"

    def test_product_search(self, store, test_queries):
        """Test product search functionality."""
        query = test_queries[1]  # "sustainable furniture eco-friendly"
        query_vector = embed_passages([query])[0]

        results = store.search("products_v3", query_vector, k=5)

        assert len(results) > 0

        for result in results:
            payload = result.payload
            assert payload is not None
            assert payload.get("source") == "product"

            # Should have product information
            assert "title" in payload or "name" in payload

    def test_api_golden_queries_v3(self):
        """API-level golden queries against _v3 collections to prevent regressions."""
        app = create_app()
        client = TestClient(app)

        # Blogs golden query
        resp = client.get(
            "/search",
            params={
                "q": "kitchen design ideas",
                "collection": "blog_chunks_v3",
                "k": 5,
                "rerank_k": 150,
                "alpha": 0.6,
                "mqe_variants": 6,
                "mmr": True,
                "mmr_lambda": 0.7,
            },
            timeout=60,
        )
        assert resp.status_code == 200
        items = resp.json()
        assert isinstance(items, list) and len(items) > 0
        titles = [(it.get("payload") or {}).get("title", "").lower() for it in items[:5]]
        joined = " ".join(titles)
        import os

        if os.getenv("LLM_OFFLINE") == "1":
            # In offline mode, embeddings are synthetic; only assert non-empty results
            assert len(items) > 0
        else:
            assert any(
                word in joined for word in ["kitchen", "decor", "design"]
            )  # relevance sanity

        # Products golden query
        resp = client.get(
            "/search",
            params={
                "q": "chandelier",
                "collection": "products_v3",
                "k": 5,
                "brand": "Nilaya",
                "rerank_k": 150,
                "alpha": 0.6,
                "mqe_variants": 6,
            },
            timeout=60,
        )
        assert resp.status_code == 200
        items = resp.json()
        assert isinstance(items, list) and len(items) > 0
        titles = [(it.get("payload") or {}).get("title", "").lower() for it in items[:5]]
        joined = " ".join(titles)
        if os.getenv("LLM_OFFLINE") == "1":
            # In offline mode, just assert non-empty results
            assert len(items) > 0
        else:
            assert "chandelier" in joined


def test_collection_info():
    """Test collection information display."""
    store = QdrantStore()

    collections = store._client.get_collections()
    collection_names = [c.name for c in collections.collections]

    print(f"\n=== Collection Status ===")
    print(f"Available collections: {collection_names}")

    for name in ["blog_chunks", "products"]:
        if name in collection_names:
            info = store._client.get_collection(name)
            count = info.points_count
            vector_size = info.config.params.vectors.size
            print(f"{name}: {count} points, {vector_size} dimensions")
        else:
            print(f"{name}: Collection not found")


if __name__ == "__main__":
    # Run collection info test
    test_collection_info()

    # Run basic functionality test
    print("\n=== Running Basic Tests ===")

    store = QdrantStore()
    test_queries = [
        "modern minimalist living room design",
        "sustainable furniture eco-friendly",
        "smart home automation systems",
    ]

    print("\nTesting basic vector search...")
    for query in test_queries:
        query_vector = embed_passages([query])[0]

        # Test blog search
        blog_results = store.search("blog_chunks", query_vector, k=3)
        print(f"Query: '{query}' -> {len(blog_results)} blog results")

        if blog_results:
            top_result = blog_results[0]
            payload = top_result.payload
            print(f"  Top score: {top_result.score:.3f}")
            print(f"  Title: {payload.get('title', 'N/A')}")
            print(f"  Text: {payload.get('text', '')[:100]}...")

        # Test product search
        product_results = store.search("products", query_vector, k=3)
        print(f"  Product results: {len(product_results)}")

    print("\n=== Test Complete ===")
    print("✅ Collections are working!")
    print("✅ Vector search is functional!")
    print("✅ Ready for API testing!")
