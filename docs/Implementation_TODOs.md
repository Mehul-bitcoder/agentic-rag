### Agentic RAG - Implementation TODOs (Shareable)

Purpose: single source of truth for build tasks you can reference from another chat. Scope aligns with `LLM_First_Principles.md` and architecture docs.

### Project Setup

- Initialize repo structure and Python 3.11+ virtual environment
- Create `requirements.txt` and lockfile; install core deps (OpenAI, qdrant-client, sentence-transformers, rank-bm25, fastapi, redis, structlog, prometheus-client, opentelemetry, pydantic, pyyaml, jinja2, pytest)
- Configure `.env` and secrets management (OpenAI API key, Redis, Qdrant)
- Add linters/formatters/type-checkers (Ruff, Black, MyPy) and `pre-commit`
- Scaffold directories per `docs/Implementation_Plan.md` project structure
- Add Makefile/Taskfile or `uv`/`pip-tools` scripts for common tasks
- Set up basic CI (lint, type-check, tests) and GitHub templates (optional)

### Foundation

- Implement LLM client abstraction with structured outputs
- Create prompt renderer loading versioned YAML prompt assets
- Build config loader and Pydantic validators for domain configs
- Add observability: structlog, metrics, tracing hooks
- Implement Redis cache and session store adapters

### Retrieval & Indexing

- Generate embeddings for blogs and products
- Create Qdrant index builders and ingestion pipeline
- Implement BM25, dense, and hybrid RRF engines
- Implement LLM-judge reranker (pairwise/listwise)

### Agents (Analysis → Quality Loop)

- Build Query Analyzer agent (intent, entities, complexity)
- Build Smart Query Generator agent (multi-aspect expansions)
- Build Task Orchestrator agent (tool selection, sequencing)
- Build Retrieval Planner agent (method, k, filters, rerank)
- Build Information Retriever agent (execute planned strategy)
- Build Context Assembler agent (curation, diversity, citations)
- Build LLM Generator agent (grounded answer, citations)
- Build Response Evaluator agent (grounding, coverage gates)
- Build Response Refiner agent (iterative improvements)

### Conversation State & Resolution

- Implement ConversationState model and Redis JSON storage
- Implement deterministic state reducer and lifecycle rules
- Implement referential resolution and selection mapping

### API

- Expose FastAPI endpoints for session and query turns
- Add selection endpoint and state snapshot endpoint

### Domain Configs

- Create home_decor `schema.yaml` and prompts per agent
- Define retrieval capabilities config (indexes, tools, methods)

### Testing & Validation

- Write unit tests for core, retrieval, and each agent
- Write integration tests for end-to-end conversational flows
- Validate portability with second domain via configs only

### Performance, Caching, Production

- Implement caching strategies and result fingerprinting
- Add production readiness: health, metrics, Dockerization

Notes:

- Follow zero-hardcoding, LLM-planned retrieval, and “always show something” principles.
- Blogs are primary grounding with citations; products are secondary suggestions.

### tasks to do later:

Once we have end-to-end flows, start Jaeger to visualize traces and tune bottlenecks.
