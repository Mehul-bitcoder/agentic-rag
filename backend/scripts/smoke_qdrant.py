from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.qdrant_client import QdrantStore, CollectionSpec
from app.retrieval.openai_embed import embed_passages
import uuid

store = QdrantStore()
dim = len(embed_passages(["probe"])[0])
name = "smoke_test_tmp"
store.recreate_collection(CollectionSpec(name=name, vector_size=dim))

vec = embed_passages(["hello world"])[0]
store.upsert(
    name, ids=[1], vectors=[vec], payloads=[{"text": "hello"}], batch_size=1
)  # or ids=[str(uuid.uuid4())]
res = store.search(name, vec, k=1)
print("search_ok:", bool(res), "score:", (res[0].score if res else None))

store._client.delete_collection(name)
