import sys

mods = [
    "fastapi",
    "qdrant_client",
    "sentence_transformers",
    "redis",
    "openai",
]

failed = []
for m in mods:
    try:
        __import__(m)
    except Exception as exc:  # pragma: no cover
        failed.append((m, repr(exc)))

if failed:
    for name, err in failed:
        print(f"IMPORT_FAIL {name}: {err}")
    sys.exit(1)

print("ok")
