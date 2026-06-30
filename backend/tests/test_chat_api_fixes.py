#!/usr/bin/env python3
"""
Test the complete chat API with fixed response structure
"""

import sys
import os
import json
import asyncio

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.api.controllers.chat_controller import ChatController, ChatRequest


async def test_chat_api_fixes():
    print("=== TESTING CHAT API FIXES ===\n")

    controller = ChatController()

    test_queries = [
        "show me rugs under 50000",
        "find me modern sofas",
        "i need bathroom lighting",
        "show me curtains",  # Should return unavailable message
    ]

    for query in test_queries:
        print(f"\n=== Testing Query: '{query}' ===")

        try:
            request = ChatRequest(query=query, session_id="test_session")
            response = await controller.chat(request)

            print(f"✅ Answer: {response.answer[:100]}...")
            print(f"📊 Blogs: {len(response.blogs)} items")
            print(f"🛍️ Products: {len(response.products)} items")

            # Check answer formatting
            if "{answer}" in response.answer:
                print("❌ FAIL: Answer still contains {answer} placeholder")
            else:
                print("✅ PASS: Answer properly formatted")

            # Check product metadata
            if response.products:
                product = response.products[0]
                meta = product.get("meta", {})
                print(f"📋 Product metadata:")
                print(f"  Title: {meta.get('title')}")
                print(f"  Price: ₹{meta.get('price', 0):,.0f}")
                print(f"  Brand: {meta.get('brand')}")
                print(f"  Category: {meta.get('category')}")
                print(f"  Image URL: {meta.get('image_url', 'N/A')}")
                print(f"  Product URL: {meta.get('product_url', 'N/A')}")
                print(f"  Description: {meta.get('description', 'N/A')[:100]}...")
                print(f"  Material: {meta.get('primary_material', 'N/A')}")
                print(f"  Color: {meta.get('colour', 'N/A')}")
                print(f"  Pattern: {meta.get('pattern', 'N/A')}")
                print(f"  End Use: {meta.get('end_use', 'N/A')}")
                print(f"  Price Band: {meta.get('price_band', 'N/A')}")
                print(f"  Room: {meta.get('inferred_room', 'N/A')}")

                if meta.get("price") is not None:
                    print("✅ PASS: Product has price metadata")
                else:
                    print("❌ FAIL: Product missing price metadata")

                if meta.get("brand"):
                    print("✅ PASS: Product has brand metadata")
                else:
                    print("❌ FAIL: Product missing brand metadata")

            # Check for duplicates
            if response.products:
                titles = [p.get("meta", {}).get("title") for p in response.products]
                unique_titles = set(titles)
                if len(titles) == len(unique_titles):
                    print("✅ PASS: No duplicate products")
                else:
                    print(f"❌ FAIL: Found {len(titles) - len(unique_titles)} duplicate products")

            print(f"⏱️ Timings: {response.timings}")

        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(test_chat_api_fixes())
