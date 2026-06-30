#!/usr/bin/env python3
"""
Test script to verify category mapping works end-to-end
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.core.agents.information_retriever import InformationRetriever
from app.retrieval.openai_embed import embed_queries
import json


def test_category_mapping():
    print("=== TESTING CATEGORY MAPPING END-TO-END ===\n")

    # Category mapping from chat controller
    CATEGORY_ALIASES = {
        "rugs": ["handmade-rugs"],
        "sofas": ["sofas-and-seating"],
        "curtains": [],
        "tables": ["dining-table"],
        "chairs": [],
        "lights": ["chandelier", "wall-lights", "pendant-light", "gate-lights"],
        "fabrics": ["fabrics"],
        "lamps": [
            "chandelier",
            "wall-lights",
            "pendant-light",
            "gate-lights",
        ],  # Map to existing light categories
        "lighting": ["chandelier", "wall-lights", "pendant-light", "gate-lights"],
        "furniture": ["dining-table", "sofas-and-seating"],
        "bathroom": ["sanware-and-flushing-systems"],
    }

    def expand_category_filter(category: str) -> list[str]:
        """Expand user category to actual collection categories."""
        category_lower = category.lower().strip()
        if category_lower in CATEGORY_ALIASES:
            return CATEGORY_ALIASES[category_lower]
        return [category_lower]

    # Test cases
    test_queries = [
        "show me rugs",
        "i want sofas",
        "find me curtains",
        "show me tables",
        "i need chairs",
        "show me lights",
        "find me fabrics",
        "show me furniture",
    ]

    retriever = InformationRetriever()

    for query in test_queries:
        print(f"\n=== Testing: '{query}' ===")

        # Extract category from query (simplified)
        category = None
        for cat in CATEGORY_ALIASES.keys():
            if cat in query.lower():
                category = cat
                break

        if category:
            print(f"Detected category: '{category}'")
            expanded = expand_category_filter(category)
            print(f"Expanded categories: {expanded}")

            if expanded:  # Only test if categories exist
                try:
                    # Create filters
                    filters = {"categories": expanded}

                    # Test retrieval
                    result = retriever.retrieve(
                        collection="products_v3", queries=[query], k=5, filters=filters
                    )

                    retrieved = result.get("retrieved", [])
                    print(f"Found {len(retrieved)} products:")

                    for i, item in enumerate(retrieved[:3]):  # Show first 3
                        payload = item.get("payload", {})
                        print(
                            f"  {i+1}. {payload.get('title', 'N/A')} (category: {payload.get('category', 'N/A')})"
                        )

                except Exception as e:
                    print(f"Error during retrieval: {e}")
            else:
                print("No matching categories found in collection")
        else:
            print("No category detected in query")


if __name__ == "__main__":
    test_category_mapping()
