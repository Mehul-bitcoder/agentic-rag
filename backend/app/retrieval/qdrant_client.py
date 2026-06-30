from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import get_settings


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    vector_size: int
    distance: qm.Distance = qm.Distance.COSINE
    on_disk: bool = False


class QdrantStore:
    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None) -> None:
        settings = get_settings()
        effective_url = str(url) if url is not None else str(settings.qdrant.url)
        effective_key = api_key or (settings.qdrant.api_key or None)
        # Embedded mode: set QDRANT_URL to embedded://
        if effective_url.startswith("embedded://"):
            # Use optional path after scheme, else default storage directory
            path = effective_url.replace("embedded://", "").strip() or "qdrant_storage"
            self._client = QdrantClient(path=path)
        else:
            # Prefer gRPC for better throughput; increase timeouts for large upserts
            self._client = QdrantClient(
                url=effective_url,
                api_key=effective_key,
                timeout=60.0,
                prefer_grpc=False,
            )

    def ensure_collection(self, spec: CollectionSpec) -> None:
        if self._client.collection_exists(spec.name):
            return
        vectors_config = qm.VectorParams(
            size=spec.vector_size, distance=spec.distance, on_disk=spec.on_disk
        )
        self._client.create_collection(collection_name=spec.name, vectors_config=vectors_config)

    def upsert(
        self,
        collection: str,
        ids: Sequence[str | int],
        vectors: Sequence[Sequence[float]],
        payloads: Optional[Sequence[Mapping[str, Any]]] = None,
        batch_size: int = 256,
    ) -> None:
        if payloads is None:
            payloads = [{} for _ in ids]
        assert len(ids) == len(vectors) == len(payloads)

        # Chunked upsert for large datasets
        for start in range(0, len(ids), batch_size):
            end = min(start + batch_size, len(ids))
            self._client.upsert(
                collection_name=collection,
                points=qm.Batch(
                    ids=list(ids[start:end]),
                    vectors=list(vectors[start:end]),
                    payloads=list(payloads[start:end]),
                ),
            )

    def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        k: int = 10,
        filter_: Optional[qm.Filter] = None,
        with_payload: bool = True,
    ) -> List[qm.ScoredPoint]:
        return self._client.search(
            collection_name=collection,
            query_vector=list(query_vector),
            limit=k,
            query_filter=filter_,
            with_payload=with_payload,
        )

    def iter_payloads(
        self,
        collection: str,
        *,
        with_vectors: bool = False,
        page_size: int = 1000,
        max_docs: Optional[int] = None,
    ) -> Iterable[Mapping[str, Any]]:
        """Iterate all payloads in a collection using Qdrant scroll.

        Yields mapping payloads; safe for large collections via paging.
        """
        fetched = 0
        next_offset: Optional[qm.ScrollOffset] = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=collection,
                with_payload=True,
                with_vectors=with_vectors,
                limit=page_size,
                offset=next_offset,
            )
            if not records:
                break
            for rec in records:
                yield rec.payload or {}
                fetched += 1
                if max_docs is not None and fetched >= max_docs:
                    return
            if next_offset is None:
                break

    def recreate_collection(self, spec: CollectionSpec) -> None:
        if self._client.collection_exists(spec.name):
            self._client.delete_collection(spec.name)
        self.ensure_collection(spec)
