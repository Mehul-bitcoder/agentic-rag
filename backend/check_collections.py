#!/usr/bin/env python3
"""Check current collection status in Qdrant."""

from app.retrieval.qdrant_client import QdrantStore


def main():
    store = QdrantStore()

    try:
        # Check if collections exist
        collections = store._client.get_collections()
        collection_names = [c.name for c in collections.collections]
        print(f"Available collections: {collection_names}")

        # Get collection info
        for name in ["blog_chunks", "products"]:
            if name in collection_names:
                info = store._client.get_collection(name)
                count = info.points_count
                print(f"{name}: {count} points")

                # Get vector config
                vector_config = info.config.params.vectors
                if hasattr(vector_config, "size"):
                    print(f"  Vector size: {vector_config.size}")
                else:
                    print(f"  Vector config: {vector_config}")
            else:
                print(f"{name}: Collection not found")

    except Exception as e:
        print(f"Error checking collections: {e}")


if __name__ == "__main__":
    main()
