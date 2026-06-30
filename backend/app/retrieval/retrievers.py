from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from functools import lru_cache
import time

from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from app.retrieval.qdrant_client import QdrantStore


@dataclass(frozen=True)
class QueryResult:
    point_id: str | int
    score: float
    payload: Mapping[str, Any] | None


def _normalize_query(text: str) -> List[str]:
    return text.lower().split()


class BM25Retriever:
    """BM25 retriever. Can be instantiated from a corpus or built persistently per collection.

    If initialized with a corpus, acts as a candidate-corpus BM25.
    Use `BM25Index.for_collection` to build a full-corpus BM25 index from Qdrant.
    """

    def __init__(self, corpus: Sequence[Tuple[str | int, str, Mapping[str, Any] | None]]):
        self._ids: List[str | int] = []
        self._payloads: List[Mapping[str, Any] | None] = []
        tokenized_corpus: List[List[str]] = []
        for pid, text, payload in corpus:
            self._ids.append(pid)
            self._payloads.append(payload)
            tokenized_corpus.append(_normalize_query(text))
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, k: int = 10) -> List[QueryResult]:
        tokens = _normalize_query(query)
        scores = self._bm25.get_scores(tokens)
        scored: List[Tuple[int, float]] = sorted(
            ((i, float(s)) for i, s in enumerate(scores)), key=lambda x: x[1], reverse=True
        )[:k]
        return [
            QueryResult(point_id=self._ids[i], score=score, payload=self._payloads[i])
            for i, score in scored
        ]


class DenseRetriever:
    """Dense retriever backed by Qdrant collections."""

    def __init__(self, store: Optional[QdrantStore] = None):
        self._store = store or QdrantStore()

    def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        k: int = 10,
        filter_: Optional[qm.Filter] = None,
    ) -> List[QueryResult]:
        points = self._store.search(
            collection=collection,
            query_vector=query_vector,
            k=k,
            filter_=filter_,
            with_payload=True,
        )
        return [
            QueryResult(point_id=p.id, score=float(p.score or 0.0), payload=p.payload)
            for p in points
        ]


class BM25Index:
    """Persistent BM25 index per collection (in-memory, rebuildable, cached).

    Builds tokens from payload['text'] or payload['title'].
    """

    def __init__(
        self, ids: List[str | int], texts: List[str], payloads: List[Mapping[str, Any] | None]
    ):
        self._ids = ids
        self._payloads = payloads
        tokenized = [_normalize_query(t) for t in texts]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, k: int) -> List[QueryResult]:
        tokens = _normalize_query(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            ((i, float(s)) for i, s in enumerate(scores)), key=lambda x: x[1], reverse=True
        )[:k]
        return [
            QueryResult(point_id=self._ids[i], score=score, payload=self._payloads[i])
            for i, score in ranked
        ]

    @staticmethod
    def _build_from_qdrant(
        collection: str, store: Optional[QdrantStore] = None, max_docs: Optional[int] = None
    ) -> "BM25Index":
        store = store or QdrantStore()
        ids: List[str | int] = []
        texts: List[str] = []
        payloads: List[Mapping[str, Any] | None] = []
        for payload in store.iter_payloads(
            collection, with_vectors=False, page_size=1000, max_docs=max_docs
        ):
            text = (payload.get("text") or payload.get("title") or "").strip()
            if not text:
                continue
            pid = payload.get("external_id") or payload.get("id") or len(ids)
            ids.append(pid)
            texts.append(text)
            payloads.append(payload)
        return BM25Index(ids, texts, payloads)

    @classmethod
    @lru_cache(maxsize=8)
    def for_collection(cls, collection: str, max_docs: Optional[int] = None) -> "BM25Index":
        return cls._build_from_qdrant(collection, max_docs=max_docs)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[List[QueryResult]],
    *,
    k: int = 10,
    rrf_k: float = 60.0,
) -> List[QueryResult]:
    """Fuse multiple ranked lists using RRF.

    score(d) = sum(1 / (rrf_k + rank_d_in_list))
    """
    aggregate: Dict[str | int, float] = {}
    payload_ref: Dict[str | int, Mapping[str, Any] | None] = {}
    for results in ranked_lists:
        for rank, res in enumerate(results, start=1):
            aggregate[res.point_id] = aggregate.get(res.point_id, 0.0) + 1.0 / (rrf_k + rank)
            if res.point_id not in payload_ref:
                payload_ref[res.point_id] = res.payload
    fused = [
        QueryResult(point_id=pid, score=score, payload=payload_ref.get(pid))
        for pid, score in aggregate.items()
    ]
    fused.sort(key=lambda r: r.score, reverse=True)
    return fused[:k]


class HybridRetriever:
    """Runs BM25 and Dense retrievers, then fuses via RRF."""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever):
        self._bm25 = bm25
        self._dense = dense

    def search(
        self,
        collection: str,
        query_text: str,
        query_vector: Sequence[float],
        k: int = 10,
        filter_: Optional[qm.Filter] = None,
    ) -> List[QueryResult]:
        lex = self._bm25.search(query_text, k=k)
        sem = self._dense.search(
            collection=collection, query_vector=query_vector, k=k, filter_=filter_
        )
        return reciprocal_rank_fusion([lex, sem], k=k)
