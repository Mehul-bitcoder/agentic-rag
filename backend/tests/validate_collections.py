#!/usr/bin/env python3
"""Comprehensive validation for blogs and products collections.

Checks:
- Existence and points count for `blog_chunks_v3` and `products_v3`
- Sample payload text completeness statistics
- Optional API smoke tests if server is running on localhost:8000
"""

from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Mapping

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.qdrant_client import QdrantStore  # noqa: E402


def summarize_collection(store: QdrantStore, collection: str, sample: int = 10) -> None:
    print(f"\n=== Collection: {collection} ===")
    try:
        info = store._client.get_collection(collection)
        print(f"Exists: ✅  Points: {info.points_count}")
    except Exception as e:
        print(f"Exists: ❌  Error: {e}")
        return

    try:
        points = store._client.scroll(
            collection_name=collection, limit=sample, with_payload=True, with_vectors=False
        )[0]
        non_empty = 0
        total_len = 0
        for p in points:
            payload: Mapping[str, object] = p.payload or {}
            text = (payload.get("text") or "") if isinstance(payload.get("text"), str) else ""
            if text:
                non_empty += 1
                total_len += len(text)
        if points:
            avg_len = total_len // max(1, non_empty)
        else:
            avg_len = 0
        print(
            f"Sample size: {len(points)}  Non-empty text: {non_empty}/{len(points)}  Avg text len (non-empty): {avg_len}"
        )
    except Exception as e:
        print(f"Scroll error: {e}")


def try_api_smoke_tests() -> None:
    import requests

    base = "http://localhost:8000"
    try:
        r = requests.get(f"{base}/health", timeout=3)
        if r.status_code != 200:
            print("\nAPI: Health check failed, skipping API tests.")
            return
        print("\nAPI: Health OK ✅ Running sample searches...")
    except Exception:
        print("\nAPI: Not reachable on localhost:8000, skipping API tests.")
        return

    def search(q: str, collection: str, k: int = 5) -> None:
        try:
            resp = requests.get(
                f"{base}/search", params={"q": q, "collection": collection, "k": k}, timeout=20
            )
            if resp.status_code != 200:
                print(f"Search {collection} '{q}': HTTP {resp.status_code}")
                return
            data = resp.json()
            print(f"Search {collection} '{q}': {len(data)} results")
            for i, item in enumerate(data[:3], 1):
                title = (item.get("payload", {}) or {}).get("title")
                print(f"  {i}. {title}")
        except Exception as e:
            print(f"Search error {collection} '{q}': {e}")

    # Blogs
    search("kitchen design ideas", "blog_chunks_v3")
    # Products
    search("chandelier", "products_v3")


def main() -> None:
    store = QdrantStore()
    summarize_collection(store, "blog_chunks_v3", sample=10)
    summarize_collection(store, "products_v3", sample=10)
    try_api_smoke_tests()


if __name__ == "__main__":
    main()
