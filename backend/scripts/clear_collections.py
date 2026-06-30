#!/usr/bin/env python3
"""Empty/clear Qdrant collections."""

import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.qdrant_client import QdrantStore
from qdrant_client.http import models as qm


def delete_collections():
    """Delete all collections in Qdrant."""
    print("=== Deleting Qdrant Collections ===")

    store = QdrantStore()

    # Get existing collections
    collections = store._client.get_collections()
    collection_names = [c.name for c in collections.collections]

    print(f"Found collections: {collection_names}")

    # Delete each collection
    for name in collection_names:
        try:
            print(f"\nDeleting collection: {name}")

            # Get collection info before deletion
            info = store._client.get_collection(name)
            point_count = info.points_count
            print(f"  Points before deletion: {point_count}")

            # Delete the entire collection
            store._client.delete_collection(name)

            # Verify it's deleted
            try:
                store._client.get_collection(name)
                print(f"  ❌ Failed to delete {name} - collection still exists")
            except:
                print(f"  ✅ Successfully deleted {name}")

        except Exception as e:
            print(f"  ❌ Error deleting {name}: {e}")

    print(f"\n=== Collection Deletion Complete ===")
    print("All collections have been deleted.")
    print("You can now recreate and re-run ingestion with:")
    print("python scripts/recreate_collections.py")
    print("python scripts/run_ingestion.py")


if __name__ == "__main__":
    delete_collections()
