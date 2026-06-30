from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.ingestion import ingest_blog_chunks, ingest_products
from app.retrieval.openai_embed import embed_passages
from app.retrieval.qdrant_client import QdrantStore, CollectionSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--blog-limit", type=int, default=1000, help="Number of blog chunks; -1 for all"
    )
    parser.add_argument(
        "--product-limit", type=int, default=2000, help="Number of products; -1 for all"
    )
    parser.add_argument("--embed-batch-size", type=int, default=256)
    parser.add_argument("--upsert-batch-size", type=int, default=1000)
    parser.add_argument(
        "--target",
        choices=["blogs", "products", "both"],
        default="both",
        help="Which dataset(s) to ingest",
    )
    parser.add_argument(
        "--recreate", action="store_true", help="Recreate collections before ingestion"
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional collection name suffix (e.g., v2 -> blog_chunks_v2)",
    )
    args = parser.parse_args()

    blog_limit = None if args.blog_limit is not None and args.blog_limit < 0 else args.blog_limit
    product_limit = (
        None if args.product_limit is not None and args.product_limit < 0 else args.product_limit
    )

    store = QdrantStore()

    def with_suffix(base: str) -> str:
        return f"{base}_{args.suffix}" if args.suffix else base

    if args.recreate:
        # Recreate selected collections to OpenAI embedding dimension
        dim = len(embed_passages(["probe"])[0])
        targets = (
            ["blog_chunks", "products"]
            if args.target == "both"
            else ["blog_chunks" if args.target == "blogs" else "products"]
        )
        for name in targets:
            store.recreate_collection(CollectionSpec(name=with_suffix(name), vector_size=dim))

    if args.target in ("blogs", "both"):
        ingest_blog_chunks(
            "data/artifacts/blog_chunks.json",
            collection=with_suffix("blog_chunks"),
            limit=blog_limit,
            embed_batch_size=args.embed_batch_size,
            upsert_batch_size=args.upsert_batch_size,
        )

    if args.target in ("products", "both"):
        ingest_products(
            "data/products/cleaned_products_cleaned.json",
            collection=with_suffix("products"),
            limit=product_limit,
            embed_batch_size=args.embed_batch_size,
            upsert_batch_size=args.upsert_batch_size,
        )

    print("ingestion_done")


if __name__ == "__main__":
    main()
