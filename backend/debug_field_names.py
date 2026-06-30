#!/usr/bin/env python3
"""
Debug script to check actual field names in the collection
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.retrieval.qdrant_client import QdrantStore
import json


def debug_field_names():
    print("=== DEBUGGING FIELD NAMES IN COLLECTION ===\n")

    try:
        qdrant = QdrantStore()
        print("✅ Connected to Qdrant successfully")

        # Get sample products to see actual field names
        print("\n=== SAMPLE PRODUCT PAYLOADS ===")
        results = qdrant._client.scroll(collection_name="products_v3", limit=5, with_payload=True)

        for i, point in enumerate(results[0]):
            payload = point.payload
            print(f"\n--- Product {i+1} ---")
            print(f"ID: {point.id}")
            print(f"Payload keys: {list(payload.keys())}")
            print(f"Full payload: {json.dumps(payload, indent=2)}")

        # Test filtering with different field names
        print(f"\n=== TESTING FILTERING WITH DIFFERENT FIELD NAMES ===")

        from qdrant_client.http import models as qm

        # Test with 'category' field
        print("\nTesting with 'category' field:")
        try:
            filter_condition = qm.FieldCondition(
                key="category", match=qm.MatchValue(value="handmade-rugs")
            )
            filter_results = qdrant._client.search(
                collection_name="products_v3",
                query_vector=[0.1] * 3072,
                query_filter=qm.Filter(must=[filter_condition]),
                limit=3,
                with_payload=True,
            )
            print(f"Found {len(filter_results)} products with 'category' field")
            for result in filter_results:
                print(
                    f"  - {result.payload.get('title', 'N/A')} (category: {result.payload.get('category', 'N/A')})"
                )
        except Exception as e:
            print(f"Error with 'category' field: {e}")

        # Test with 'category_norm' field
        print("\nTesting with 'category_norm' field:")
        try:
            filter_condition = qm.FieldCondition(
                key="category_norm", match=qm.MatchValue(value="handmade-rugs")
            )
            filter_results = qdrant._client.search(
                collection_name="products_v3",
                query_vector=[0.1] * 3072,
                query_filter=qm.Filter(must=[filter_condition]),
                limit=3,
                with_payload=True,
            )
            print(f"Found {len(filter_results)} products with 'category_norm' field")
            for result in filter_results:
                print(
                    f"  - {result.payload.get('title', 'N/A')} (category: {result.payload.get('category', 'N/A')})"
                )
        except Exception as e:
            print(f"Error with 'category_norm' field: {e}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    debug_field_names()
