#!/usr/bin/env python3
"""Simple diagnostic test for Qdrant collections."""

import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.qdrant_client import QdrantStore
from app.retrieval.openai_embed import embed_passages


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

            # Try to get a single point to test basic access
            try:
                points = store._client.scroll(name, limit=1)
                if points[0]:
                    print(f"  ✅ Can access points in {name}")
                    point = points[0][0]
                    print(f"  Point ID: {point.id}")
                    print(
                        f"  Vector length: {len(point.vector) if hasattr(point, 'vector') else 'N/A'}"
                    )
                else:
                    print(f"  ❌ No points found in {name}")
            except Exception as e:
                print(f"  ❌ Error accessing points in {name}: {e}")
        else:
            print(f"{name}: Collection not found")


def test_embedding_dimension():
    """Test embedding dimension."""
    print(f"\n=== Testing Embedding Dimension ===")

    try:
        test_text = "test query"
        vector = embed_passages([test_text])[0]
        print(f"✅ Embedding successful: {len(vector)} dimensions")
        print(f"First 5 values: {vector[:5]}")
        return vector
    except Exception as e:
        print(f"❌ Embedding failed: {e}")
        return None


def test_simple_search():
    """Test simple search with error handling."""
    print(f"\n=== Testing Simple Search ===")

    store = QdrantStore()

    # Test embedding first
    test_query = "modern design"
    try:
        query_vector = embed_passages([test_query])[0]
        print(f"✅ Query embedding successful: {len(query_vector)} dimensions")
    except Exception as e:
        print(f"❌ Query embedding failed: {e}")
        return

    # Test search with error handling
    try:
        print(f"Testing search with query: '{test_query}'")
        results = store.search("blog_chunks", query_vector, k=1)
        print(f"✅ Search successful: {len(results)} results")

        if results:
            result = results[0]
            print(f"Top result score: {result.score:.3f}")
            print(f"Payload keys: {list(result.payload.keys()) if result.payload else 'None'}")
    except Exception as e:
        print(f"❌ Search failed: {e}")

        # Try alternative approach - get collection info
        try:
            info = store._client.get_collection("blog_chunks")
            print(f"Collection info: {info.points_count} points")
            print(f"Vector config: {info.config.params.vectors}")
        except Exception as e2:
            print(f"❌ Collection info also failed: {e2}")


def test_collection_recreation():
    """Test if we need to recreate collections."""
    print(f"\n=== Testing Collection Recreation ===")

    store = QdrantStore()

    # Check if collections need to be recreated
    try:
        info = store._client.get_collection("blog_chunks")
        vector_size = info.config.params.vectors.size
        print(f"Current blog_chunks vector size: {vector_size}")

        if vector_size != 3072:
            print(f"⚠️  Vector size mismatch! Expected 3072, got {vector_size}")
            print("This might be causing the search error.")
        else:
            print("✅ Vector size is correct (3072)")

    except Exception as e:
        print(f"❌ Error checking collection: {e}")


if __name__ == "__main__":
    print("=== Qdrant Diagnostic Test ===")

    test_collection_info()
    test_embedding_dimension()
    test_collection_recreation()
    test_simple_search()

    print("\n=== Diagnostic Complete ===")
    print("If search is failing, we may need to:")
    print("1. Recreate collections with correct dimensions")
    print("2. Check Qdrant server status")
    print("3. Verify embedding model consistency")
