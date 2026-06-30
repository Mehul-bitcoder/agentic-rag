from __future__ import annotations

from typing import List

from app.core.llm import LLMClient, Message
from app.config import get_settings
import os


def expand_query(base_query: str, max_variants: int = 4) -> List[str]:
    settings = get_settings()
    # Offline/testing mode: skip LLM and return base + trivial variants
    if os.getenv("LLM_OFFLINE") == "1" or not settings.openai.api_key:
        variants = [base_query]
        # simple heuristic variants
        if "modern" not in base_query.lower():
            variants.append(base_query + " modern")
        if "ideas" not in base_query.lower():
            variants.append(base_query + " ideas")
        return variants[: max(1, max_variants)]
    client = LLMClient(api_key=settings.openai.api_key, model="gpt-4o-mini")
    prompt = (
        "Rewrite the user query into concise search variants that capture synonyms,"
        " intents, and paraphrases. Return a JSON list of strings only.\n"
        f"Query: {base_query}"
    )
    resp = client.chat(
        [
            Message(role="system", content="You are a search query rewriting assistant."),
            Message(role="user", content=prompt),
        ],
        response_format={"type": "json_object"},
    )
    import json

    content = resp.get("message", {}).get("content") or "{}"
    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            # accept either {"variants": [...]} or {"list": [...]} or a top-level array
            for key in ("variants", "queries", "list"):
                if isinstance(obj.get(key), list):
                    variants = [str(x) for x in obj[key]][:max_variants]
                    return [base_query] + [v for v in variants if v.strip()]
        if isinstance(obj, list):
            variants = [str(x) for x in obj][:max_variants]
            return [base_query] + [v for v in variants if v.strip()]
    except Exception:
        pass
    return [base_query]
