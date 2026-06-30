import sys
import time
import os

# Ensure `app` package is importable when running the file directly.
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_BACKEND_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_BACKEND_DIR not in sys.path:
    sys.path.insert(0, PROJECT_BACKEND_DIR)

from app.core.llm.client import LLMClient  # noqa: E402
from app.core.llm.client import Message  # noqa: E402
from app.config import get_settings  # noqa: E402

settings = get_settings()
api_key = settings.openai.api_key
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set in backend/.env")

client = LLMClient(api_key=api_key, model="gpt-4o-mini", request_timeout_seconds=10)

start = time.time()
# Cap completion to isolate latency from long generations
result = client.chat(
    [Message(role="user", content="modern bedroom design ideas")],
    max_tokens=100,
)
end = time.time()

print(f"Time taken: {end - start:.2f} seconds")
print(f"Result: {result}")
