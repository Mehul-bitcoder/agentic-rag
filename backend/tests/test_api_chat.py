from __future__ import annotations

import os
import sys
from typing import Dict, Any

import pytest
from fastapi.testclient import TestClient

# Ensure backend root on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires real OPENAI_API_KEY")
def test_chat_endpoint_live():
    # Import the FastAPI app
    from app.api.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            json={
                "query": "modern bedroom ideas for small spaces",
                "history": [],
                "force_quality_path": True,
                "max_context_tokens": 1200,
            },
        )
        assert resp.status_code == 200
        data: Dict[str, Any] = resp.json()
        assert isinstance(data.get("answer"), str)
        assert data.get("citations") is not None


if __name__ == "__main__":
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__]))
