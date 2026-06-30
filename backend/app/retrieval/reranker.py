from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional, Sequence

from app.core.llm import LLMClient, Message


@dataclass(frozen=True)
class RankedDoc:
    point_id: str | int
    score: float
    text: str
    payload: Mapping[str, Any] | None


class LLMJudgeReranker:
    """LLM-judge reranker scaffold.

    Given a query and candidate docs, asks the LLM to rank or filter them.
    Returns the same docs in LLM-preferred order with adjusted scores.
    """

    def __init__(self, client: LLMClient) -> None:
        self._client = client

    def rerank(
        self,
        query: str,
        candidates: Sequence[RankedDoc],
        *,
        max_docs: int = 20,
    ) -> List[RankedDoc]:
        if not candidates:
            return []
        subset = list(candidates)[:max_docs]
        prompt = self._build_prompt(query, subset)
        resp = self._client.chat(
            [
                Message(role="system", content="You are a meticulous ranking judge for retrieval."),
                Message(role="user", content=prompt),
            ]
        )
        order = self._parse_order(resp.get("message", {}).get("content") or "")
        # Reorder by returned ids; unknown ids keep original order at the end
        id_to_doc = {str(d.point_id): d for d in subset}
        ranked: List[RankedDoc] = []
        seen = set()
        for pid in order:
            d = id_to_doc.get(pid)
            if d:
                seen.add(pid)
                ranked.append(
                    RankedDoc(point_id=d.point_id, score=1.0, text=d.text, payload=d.payload)
                )
        # Append leftovers
        for d in subset:
            pid = str(d.point_id)
            if pid not in seen:
                ranked.append(d)
        return ranked

    def _build_prompt(self, query: str, docs: Sequence[RankedDoc]) -> str:
        lines = [
            f"Query: {query}",
            'Rank the following documents (best to worst). Return JSON: {"order": ["<id>", ...]}',
        ]
        for d in docs:
            lines.append(f"- id={d.point_id} text={d.text[:500]}")
        return "\n".join(lines)

    def _parse_order(self, content: str) -> List[str]:
        import json

        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and isinstance(obj.get("order"), list):
                return [str(x) for x in obj["order"]]
        except Exception:
            pass
        # Fallback: try to read ids line-by-line
        ids: List[str] = []
        for line in content.splitlines():
            if "id=" in line:
                ids.append(line.split("id=")[-1].strip())
        return ids
