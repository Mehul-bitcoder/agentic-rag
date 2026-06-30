#!/usr/bin/env python3
"""
Comprehensive test for category mapping with Excel data
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.core.agents.information_retriever import InformationRetriever
import json


def test_comprehensive_categories():
    print("=== COMPREHENSIVE CATEGORY TESTING ===\n")

    # Updated category mapping based on Excel data
    CATEGORY_ALIASES = {
        # Main Categories
        "bath": [
            "bathroom-essentials",
            "faucets-and-fittings",
            "kitchen-sinks-and-faucets",
            "sanware-and-flushing-systems",
            "showering-systems",
            "vanities",
        ],
        "furniture": [
            "accent-chair",
            "bar-units",
            "bed",
            "bedside-table",
            "bench",
            "bookshelf",
            "centre-table",
            "console-table",
            "dining-chair",
            "dining-table",
            "living-room-tables",
            "recliner",
            "sectional-sofa",
            "side-table",
            "sofas-and-seating",
            "stool",
            "storage-cabinet",
            "study-table",
        ],
        "lights": [
            "ceiling-lights",
            "chandelier",
            "floor-lamps",
            "garden-lights",
            "gate-lights",
            "pendant-light",
            "table-lamps",
            "wall-lights",
        ],
        "rugs": ["handmade-rugs"],
        "furnishing": ["fabrics", "essentials-and-allied"],
        # Specific Sub-categories (user-friendly terms)
        "sofas": ["sofas-and-seating", "sectional-sofa"],
        "chairs": ["dining-chair", "accent-chair"],
        "tables": [
            "dining-table",
            "centre-table",
            "console-table",
            "side-table",
            "living-room-tables",
            "study-table",
        ],
        "beds": ["bed"],
        "storage": ["storage-cabinet", "bar-units", "bookshelf"],
        "lamps": ["table-lamps", "floor-lamps"],
        "chandeliers": ["chandelier"],
        "pendant": ["pendant-light"],
        "wall": ["wall-lights"],
        "ceiling": ["ceiling-lights"],
        "garden": ["garden-lights"],
        "gate": ["gate-lights"],
        "fabrics": ["fabrics"],
        "bathroom": ["bathroom-essentials", "sanware-and-flushing-systems", "vanities"],
        "faucets": ["faucets-and-fittings", "kitchen-sinks-and-faucets"],
        "shower": ["showering-systems"],
        # Unavailable categories (empty list for proper handling)
        "curtains": [],  # Not available in data
        "blinds": [],  # Not available in data
        "drapes": [],  # Not available in data
        "carpets": [],  # Only handmade-rugs available
        "mattresses": [],  # Not available in data
        "pillows": [],  # Not available in data
        "decor": [],  # Not available as separate category
    }

    def expand_category_filter(category: str) -> list[str]:
        """Expand user category to actual collection categories."""
        category_lower = category.lower().strip()
        if category_lower in CATEGORY_ALIASES:
            return CATEGORY_ALIASES[category_lower]
        return [category_lower]

    # Test cases covering all scenarios
    test_cases = [
        # Available categories
        ("show me rugs", "rugs", True),
        ("i want sofas", "sofas", True),
        ("find me chairs", "chairs", True),
        ("show me tables", "tables", True),
        ("i need lights", "lights", True),
        ("find me fabrics", "fabrics", True),
        ("show me furniture", "furniture", True),
        ("i want bathroom products", "bathroom", True),
        # Unavailable categories
        ("show me curtains", "curtains", False),
        ("find me blinds", "blinds", False),
        ("i need mattresses", "mattresses", False),
        ("show me pillows", "pillows", False),
        # Specific sub-categories
        ("show me chandeliers", "chandeliers", True),
        ("find me pendant lights", "pendant", True),
        ("i need dining chairs", "chairs", True),
        ("show me storage cabinets", "storage", True),
    ]

    retriever = InformationRetriever()

    for query, expected_category, should_have_results in test_cases:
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

            if expanded:  # Available category
                try:
                    # Create filters
                    filters = {"categories": expanded}

                    # Test retrieval
                    result = retriever.retrieve(
                        collection="products_v3", queries=[query], k=3, filters=filters
                    )

                    retrieved = result.get("retrieved", [])
                    print(f"✅ Found {len(retrieved)} products:")

                    for i, item in enumerate(retrieved[:2]):  # Show first 2
                        payload = item.get("payload", {})
                        print(
                            f"  {i+1}. {payload.get('title', 'N/A')} (category: {payload.get('category', 'N/A')})"
                        )

                    # Verify results match expectation
                    if should_have_results and len(retrieved) > 0:
                        print("✅ PASS: Found expected products")
                    elif should_have_results and len(retrieved) == 0:
                        print("❌ FAIL: Expected products but found none")
                    else:
                        print("❌ FAIL: Unexpected results")

                except Exception as e:
                    print(f"❌ Error during retrieval: {e}")
            else:  # Unavailable category
                print("❌ Category not available in collection")
                if not should_have_results:
                    print("✅ PASS: Correctly identified as unavailable")
                else:
                    print("❌ FAIL: Should have been available")
        else:
            print("No category detected in query")


if __name__ == "__main__":
    test_comprehensive_categories()
