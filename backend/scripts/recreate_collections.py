#!/usr/bin/env python3
"""Recreate Qdrant collections with correct dimensions."""

import sys
import os
import argparse
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.openai_embed import embed_passages
from app.retrieval.qdrant_client import QdrantStore, CollectionSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Optional collection name suffix (e.g., v2 -> blog_chunks_v2)",
    )
    args = parser.parse_args()

    # Probe OpenAI embedding dimension by embedding one token
    dim = len(embed_passages(["probe"])[0])
    store = QdrantStore()

    def with_suffix(base: str) -> str:
        return f"{base}_{args.suffix}" if args.suffix else base

    for name in [with_suffix("blog_chunks"), with_suffix("products")]:
        store.recreate_collection(CollectionSpec(name=name, vector_size=dim))
    print(f"collections_recreated_with_dim={dim} suffix={args.suffix or 'none'}")


if __name__ == "__main__":
    main()
