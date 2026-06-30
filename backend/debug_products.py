#!/usr/bin/env python3
"""
Debug script to investigate product data and filtering issues
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.retrieval.qdrant_client import QdrantStore
import json


def debug_product_data():
    print("=== DEBUGGING PRODUCT DATA ISSUES ===\n")

    try:
        # Connect to Qdrant
        qdrant = QdrantStore()
        print("✅ Connected to Qdrant successfully")

        # Get sample products to see what categories exist
        print("\n=== SAMPLE PRODUCTS FROM COLLECTION ===")
        results = qdrant._client.scroll(collection_name="products_v3", limit=20, with_payload=True)

        categories = set()
        brands = set()

        for i, point in enumerate(results[0]):
            payload = point.payload
            print(f"\n--- Product {i+1} ---")
            print(f"ID: {point.id}")
            print(f"Title: {payload.get('title', 'N/A')}")
            print(f"Category: {payload.get('category', 'N/A')}")
            print(f"Brand: {payload.get('brand', 'N/A')}")
            print(f"Price: {payload.get('price', 'N/A')}")

            if "category" in payload:
                categories.add(payload["category"])
            if "brand" in payload:
                brands.add(payload["brand"])

        print(f"\n=== UNIQUE CATEGORIES FOUND ({len(categories)}) ===")
        for cat in sorted(categories):
            print(f"- {cat}")

        print(f"\n=== UNIQUE BRANDS FOUND ({len(brands)}) ===")
        for brand in sorted(brands):
            print(f"- {brand}")

        # Test filtering by category
        print(f"\n=== TESTING CATEGORY FILTERING ===")
        test_categories = ["rugs", "sofas", "curtains", "tables", "chairs"]

        for test_cat in test_categories:
            print(f"\nTesting category: '{test_cat}'")
            try:
                # Test exact match filter
                from qdrant_client.http import models as qm

                filter_condition = qm.FieldCondition(
                    key="category", match=qm.MatchValue(value=test_cat)
                )

                filter_results = qdrant._client.search(
                    collection_name="products_v3",
                    query_vector=[0.1] * 3072,  # text-embedding-3-large dimensions
                    query_filter=qm.Filter(must=[filter_condition]),
                    limit=5,
                    with_payload=True,
                )

                print(f"  Found {len(filter_results)} products for '{test_cat}'")
                for result in filter_results:
                    print(f"    - {result.payload.get('title', 'N/A')} (score: {result.score:.3f})")

            except Exception as e:
                print(f"  Error filtering by '{test_cat}': {e}")

        # Test case-insensitive filtering
        print(f"\n=== TESTING CASE-INSENSITIVE FILTERING ===")
        for test_cat in ["Rugs", "SOFAS", "Curtains"]:
            print(f"\nTesting case-insensitive: '{test_cat}'")
            try:
                # Try to find products with similar category names
                all_results = qdrant._client.scroll(
                    collection_name="products_v3", limit=100, with_payload=True
                )

                matches = []
                for point in all_results[0]:
                    payload = point.payload
                    if "category" in payload:
                        cat = payload["category"].lower()
                        if test_cat.lower() in cat or cat in test_cat.lower():
                            matches.append(payload)

                print(f"  Found {len(matches)} potential matches for '{test_cat}'")
                for match in matches[:3]:  # Show first 3
                    print(
                        f"    - {match.get('title', 'N/A')} (category: {match.get('category', 'N/A')})"
                    )

            except Exception as e:
                print(f"  Error with case-insensitive search for '{test_cat}': {e}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    debug_product_data()
