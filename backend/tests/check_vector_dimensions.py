#!/usr/bin/env python3
"""Check actual stored vector dimensions in Qdrant."""

import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.qdrant_client import QdrantStore


def check_stored_vector_dimensions():
    """Check the actual dimensions of stored vectors."""
    print("=== Checking Stored Vector Dimensions ===")

    store = QdrantStore()

    # Get a sample point from blog_chunks
    try:
        points = store._client.scroll("blog_chunks", limit=1, with_vectors=True)
        if points[0]:
            point = points[0][0]
            print(f"✅ Retrieved point from blog_chunks")
            print(f"Point ID: {point.id}")

            # Check if vector exists and its length
            if hasattr(point, "vector") and point.vector is not None:
                vector_length = len(point.vector)
                print(f"Stored vector length: {vector_length}")

                if vector_length == 3072:
                    print("✅ Vector dimensions match collection config (3072)")
                elif vector_length == 1024:
                    print("❌ Vector dimensions are 1024 (old e5-large-v2 model)")
                    print("This explains the OutputTooSmall error!")
                else:
                    print(f"❌ Unexpected vector length: {vector_length}")

                # Show first few values
                print(f"First 5 vector values: {point.vector[:5]}")
            else:
                print("❌ No vector found in point")

    except Exception as e:
        print(f"❌ Error retrieving point: {e}")

    # Check products collection too
    print(f"\n=== Checking Products Collection ===")
    try:
        points = store._client.scroll("products", limit=1, with_vectors=True)
        if points[0]:
            point = points[0][0]
            print(f"✅ Retrieved point from products")

            if hasattr(point, "vector") and point.vector is not None:
                vector_length = len(point.vector)
                print(f"Stored vector length: {vector_length}")

                if vector_length == 3072:
                    print("✅ Vector dimensions match collection config (3072)")
                elif vector_length == 1024:
                    print("❌ Vector dimensions are 1024 (old e5-large-v2 model)")
                else:
                    print(f"❌ Unexpected vector length: {vector_length}")
            else:
                print("❌ No vector found in point")

    except Exception as e:
        print(f"❌ Error retrieving point from products: {e}")


def suggest_solution():
    """Suggest solution based on findings."""
    print(f"\n=== Solution ===")
    print("The issue is likely that:")
    print("1. Collections were recreated with 3072 dimensions")
    print("2. But vectors were stored with 1024 dimensions (old model)")
    print("3. This causes dimension mismatch during search")
    print("")
    print("To fix this, you need to:")
    print("1. Delete the existing collections")
    print("2. Recreate them with correct dimensions")
    print("3. Re-run the ingestion with text-embedding-3-large")
    print("")
    print("Run these commands:")
    print("python scripts/recreate_collections.py")
    print("python scripts/run_ingestion.py")


if __name__ == "__main__":
    check_stored_vector_dimensions()
    suggest_solution()
