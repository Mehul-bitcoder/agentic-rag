import json
import sys
import httpx

BASE = "http://localhost:8000"


def run(text: str):
    payload = {
        "query": text,
        "session_id": "debug-repro",
        "conversation_history": [{"role": "user", "content": "hi"}],
    }
    r = httpx.post(f"{BASE}/ask", json=payload, timeout=30.0)
    print("status:", r.status_code)
    try:
        print(json.dumps(r.json(), indent=2))
    except Exception:
        print(r.text)


if __name__ == "__main__":
    txt = sys.argv[1] if len(sys.argv) > 1 else "hi"
    run(txt)
