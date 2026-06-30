#!/usr/bin/env python3
"""Test v2 collections specifically."""

import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.qdrant_client import QdrantStore
from app.retrieval.openai_embed import embed_passages


def test_v2_collections():
    """Test v2 collections specifically."""
    print("=== Testing V2 Collections ===")

    store = QdrantStore()

    # Test v2 collections
    v2_collections = ["blog_chunks_v2", "products_v2"]

    for name in v2_collections:
        try:
            print(f"\nTesting {name}...")

            # Get collection info
            info = store._client.get_collection(name)
            count = info.points_count
            vector_size = info.config.params.vectors.size
            print(f"  Points: {count}, Vector size: {vector_size}")

            # Test search
            query_vector = embed_passages(["modern design"])[0]
            results = store.search(name, query_vector, k=3)

            print(f"  ✅ Search successful: {len(results)} results")
            if results:
                print(f"  Top score: {results[0].score:.3f}")
                payload = results[0].payload
                print(f"  Title: {payload.get('title', 'N/A')}")
                print(f"  Text: {payload.get('text', '')[:100]}...")

        except Exception as e:
            print(f"  ❌ Error testing {name}: {e}")


def test_search_api_v2():
    """Test search API with v2 collections."""
    print(f"\n=== Testing Search API with V2 Collections ===")

    try:
        import requests

        # Test blog_chunks_v2
        response = requests.get(
            "http://localhost:8000/search",
            params={"q": "modern minimalist design", "collection": "blog_chunks_v2", "k": 3},
        )

        if response.status_code == 200:
            results = response.json()
            print(f"✅ API search successful: {len(results)} results")
            if results:
                print(f"Top result score: {results[0]['score']:.3f}")
        else:
            print(f"❌ API search failed: {response.status_code}")

    except Exception as e:
        print(f"❌ API test error: {e}")


if __name__ == "__main__":
    test_v2_collections()
    test_search_api_v2()
