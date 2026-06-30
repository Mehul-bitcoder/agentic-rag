from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

from qdrant_client.http import models as qm
from tqdm import tqdm

from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.openai_embed import embed_passages
from app.retrieval.qdrant_client import CollectionSpec, QdrantStore


def _stable_uuid(source: str) -> str:
    # Deterministic UUID5 acceptable by Qdrant for point IDs
    return str(uuid.uuid5(uuid.NAMESPACE_URL, source))


@dataclass(frozen=True)
class IngestionConfig:
    collection_name: str
    upsert_batch_size: int = 1000
    embed_batch_size: int = 256


def _ensure_collection_for_vectors(store: QdrantStore, name: str, vector_size: int) -> None:
    store.ensure_collection(
        CollectionSpec(name=name, vector_size=vector_size, distance=qm.Distance.COSINE)
    )


def ingest_items(
    items: Sequence[Mapping[str, Any]],
    *,
    to_text_and_payload: Callable[[Mapping[str, Any]], Tuple[str, Mapping[str, Any]]],
    embedder: Optional[EmbeddingModel] = None,
    store: Optional[QdrantStore] = None,
    config: Optional[IngestionConfig] = None,
) -> None:
    cfg = config or IngestionConfig(collection_name="documents")
    emb = embedder or EmbeddingModel()
    qstore = store or QdrantStore()

    # Materialize lightweight lists
    all_texts: List[str] = []
    all_payloads: List[Mapping[str, Any]] = []
    all_ids: List[str] = []
    for it in items:
        text, payload = to_text_and_payload(it)
        all_texts.append(text)
        all_payloads.append(payload)
        source_key = (
            str(payload.get("external_id"))
            or str(payload.get("chunk_id"))
            or str(payload.get("post_id"))
            or text
        )
        all_ids.append(_stable_uuid(source_key))

    if not all_texts:
        return

    # Ensure collection once using a probe vector
    probe_vec = embed_passages([all_texts[0]])[0]
    _ensure_collection_for_vectors(qstore, cfg.collection_name, len(probe_vec))

    n = len(all_texts)
    bs = max(1, int(cfg.embed_batch_size))
    pbar = tqdm(total=n, desc="Batches", unit="pts")
    for start in range(0, n, bs):
        end = min(start + bs, n)
        texts = all_texts[start:end]
        ids = all_ids[start:end]
        payloads = all_payloads[start:end]
        vectors = embed_passages(texts)
        if not vectors:
            continue
        qstore.upsert(
            cfg.collection_name,
            ids=ids,
            vectors=vectors,
            payloads=payloads,
            batch_size=cfg.upsert_batch_size,
        )
        pbar.update(end - start)
    pbar.close()


# Specific loaders for project datasets


def load_json_array(path: str | Path) -> List[Mapping[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data  # type: ignore[return-value]
    # if file contains an object with "items" field
    return list(data.get("items", []))  # type: ignore[return-value]


def ingest_blog_chunks(
    blog_chunks_path: str | Path,
    *,
    collection: str = "blog_chunks",
    embedder: Optional[EmbeddingModel] = None,
    store: Optional[QdrantStore] = None,
    limit: Optional[int] = None,
    embed_batch_size: Optional[int] = None,
    upsert_batch_size: Optional[int] = None,
) -> None:
    items = load_json_array(blog_chunks_path)
    if limit is not None:
        items = items[: int(limit)]

    def mapper(obj: Mapping[str, Any]) -> Tuple[str, Mapping[str, Any]]:
        # Expecting fields like: {"chunk_id","post_id","title","chunk","url","tags",...}
        text = str(obj.get("chunk_text") or obj.get("chunk") or obj.get("text") or "")
        payload = {
            "external_id": obj.get("chunk_id") or obj.get("id"),
            "post_id": obj.get("post_id"),
            "title": obj.get("title"),
            "url": obj.get("url"),
            "tags": obj.get("tags"),
            "source": "blog",
            "text": text,
        }
        return text, payload

    ingest_items(
        items,
        to_text_and_payload=mapper,
        embedder=embedder,
        store=store,
        config=IngestionConfig(
            collection_name=collection,
            embed_batch_size=embed_batch_size or IngestionConfig.embed_batch_size,  # type: ignore[attr-defined]
            upsert_batch_size=upsert_batch_size or IngestionConfig.upsert_batch_size,  # type: ignore[attr-defined]
        ),
    )


def ingest_products(
    products_path: str | Path,
    *,
    collection: str = "products",
    embedder: Optional[EmbeddingModel] = None,
    store: Optional[QdrantStore] = None,
    limit: Optional[int] = None,
    embed_batch_size: Optional[int] = None,
    upsert_batch_size: Optional[int] = None,
) -> None:
    items = load_json_array(products_path)
    if limit is not None:
        items = items[: int(limit)]

    def mapper(obj: Mapping[str, Any]) -> Tuple[str, Mapping[str, Any]]:
        # Build a compact textual representation for semantic search
        title = str(obj.get("title") or obj.get("name") or "")
        desc = str(obj.get("description") or obj.get("desc") or "")
        text = f"{title}\n\n{desc}".strip()
        # Normalize facets for exact filtering at query time
        brand_raw = obj.get("brand")
        brand_norm = str(brand_raw).strip().lower() if brand_raw is not None else None
        # Derive category from available fields to support filtering
        category_raw = obj.get("category") or obj.get("sub_category") or obj.get("main_category")
        category_norm = str(category_raw).strip().lower() if category_raw is not None else None
        payload = {
            "external_id": obj.get("id") or obj.get("sku"),
            "title": title,
            "price": obj.get("price"),
            "brand": brand_raw,
            "brand_norm": brand_norm,
            "category": category_raw,
            "category_norm": category_norm,
            "url": obj.get("url") or obj.get("link"),
            "source": "product",
            "text": text,
            # Rich product metadata
            "product_url": obj.get("product_url"),
            "image_url": obj.get("image_url"),
            "description": obj.get("description"),
            "detailed_description": obj.get("detailed_description"),
            "primary_material": obj.get("primary_material"),
            "pattern": obj.get("pattern"),
            "colour": obj.get("colour"),
            "end_use": obj.get("end_use"),
            "manufacture_details": obj.get("manufacture_details"),
            "country_of_origin": obj.get("country_of_origin"),
            "discount_percentage": obj.get("discount_percentage"),
            "price_band": obj.get("price_band"),
            "material_category": obj.get("material_category"),
            "color_family": obj.get("color_family"),
            "inferred_room": obj.get("inferred_room"),
            "inferred_size": obj.get("inferred_size"),
        }
        return text, payload

    ingest_items(
        items,
        to_text_and_payload=mapper,
        embedder=embedder,
        store=store,
        config=IngestionConfig(
            collection_name=collection,
            embed_batch_size=embed_batch_size or IngestionConfig.embed_batch_size,  # type: ignore[attr-defined]
            upsert_batch_size=upsert_batch_size or IngestionConfig.upsert_batch_size,  # type: ignore[attr-defined]
        ),
    )
