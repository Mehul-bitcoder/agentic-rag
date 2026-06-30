from __future__ import annotations

from typing import Dict, List, Mapping, Tuple

from app.retrieval.retrievers import QueryResult


def znormalize(scores: List[float]) -> List[float]:
    if not scores:
        return scores
    import math

    m = sum(scores) / len(scores)
    v = sum((s - m) ** 2 for s in scores) / max(1, (len(scores) - 1))
    sd = math.sqrt(v) or 1.0
    return [(s - m) / sd for s in scores]


def weighted_hybrid(
    dense: List[QueryResult],
    bm25: List[QueryResult],
    *,
    k: int = 10,
    alpha: float = 0.7,
) -> List[QueryResult]:
    """Weighted blend of normalized dense and bm25 scores."""
    dense_scores = {r.point_id: r.score for r in dense}
    bm25_scores = {r.point_id: r.score for r in bm25}
    all_ids = set(dense_scores) | set(bm25_scores)
    dn = znormalize(list(dense_scores.values()))
    bn = znormalize(list(bm25_scores.values()))

    # map back normalized scores by rank order
    def map_norm(raw: Dict, norm_list: List[float]) -> Dict:
        items = list(raw.items())
        # keep ordering consistent
        items.sort(key=lambda kv: kv[1], reverse=True)
        return {pid: norm_list[i] for i, (pid, _) in enumerate(items)}

    dense_norm = map_norm(dense_scores, dn)
    bm25_norm = map_norm(bm25_scores, bn)

    fused: List[Tuple[object, float]] = []
    for pid in all_ids:
        s = alpha * dense_norm.get(pid, 0.0) + (1 - alpha) * bm25_norm.get(pid, 0.0)
        fused.append((pid, s))
    fused.sort(key=lambda x: x[1], reverse=True)

    payload_map: Dict[object, Mapping] = {r.point_id: r.payload for r in dense}
    payload_map.update({r.point_id: r.payload for r in bm25})
    return [
        QueryResult(point_id=pid, score=score, payload=payload_map.get(pid))
        for pid, score in fused[:k]
    ]


def _token_set(text: str) -> set:
    return {t for t in (text or "").lower().split() if t}


def mmr_diversify(
    results: List[QueryResult],
    *,
    k: int,
    lambda_param: float = 0.7,
) -> List[QueryResult]:
    """Approximate MMR diversification using token-overlap similarity.

    This avoids embedding recompute; adequate for headline/short texts.
    """
    if not results:
        return []
    k = max(1, min(k, len(results)))
    selected: List[QueryResult] = []
    candidate = results[:]

    token_cache: Dict[object, set] = {}
    for r in results:
        payload = r.payload or {}
        title_or_text = payload.get("text") or payload.get("title") or ""
        token_cache[r.point_id] = _token_set(str(title_or_text))

    while candidate and len(selected) < k:
        best = None
        best_score = float("-inf")
        for r in candidate:
            relevance = r.score
            if not selected:
                score = relevance
            else:
                sim = 0.0
                rtoks = token_cache.get(r.point_id, set())
                for s in selected:
                    stoks = token_cache.get(s.point_id, set())
                    inter = len(rtoks & stoks)
                    union = len(rtoks | stoks) or 1
                    jacc = inter / union
                    if jacc > sim:
                        sim = jacc
                score = lambda_param * relevance - (1 - lambda_param) * sim
            if score > best_score:
                best_score = score
                best = r
        selected.append(best)  # type: ignore
        candidate = [x for x in candidate if x.point_id != best.point_id]  # type: ignore
    return selected
