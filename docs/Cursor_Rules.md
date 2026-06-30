## Cursor Rules for Agentic RAG (Home Decor)

Purpose: Shared engineering guardrails for building a scalable, reusable, LLM-controlled agentic RAG system grounded on blogs and product catalog.

### Architecture & Ownership

- Prefer LLM-controlled orchestration (GPT-4 class) for routing, clarifications, OOD, graders.
- Keep components loosely coupled with clean interfaces: ingestion, indexing, retrieval, re-rank, dialog policy, tools, grading, eval.
- All decisions and thresholds must be config-driven, not hard-coded in code paths.

### Scalability & Reusability

- Make data pipelines schema-configurable; avoid dataset-specific branching in code.
- Use feature flags for experimental components (retriever type, re-rankers, chunking modes, multi-query rewrite).
- Separate domain dictionaries (material/category synonyms, color families, room keywords) into editable configs.
- Avoid brittle string equality checks; use normalization utilities.

### Data-first Principles

- Always assess data before building features; ship cleaners/normalizers before indexes.
- Preserve raw inputs; derive fields in separate columns/keys with reliability flags.
- Never fabricate missing values; prefer null + flags + inference notes.

### LLM Usage

- GPT-4 class models for: intent router, OOD detection, clarification policy, self-graders, answer refinement.
- Dynamic clarification count (0–3+); skip-logic if facet already implied.
- Router confidence: expose calibrated confidence; dual retrieval on low confidence.

### Retrieval & Ranking

- Maintain pluggable retrieval stack: BM25/dense/SPLADE/ColBERT; choose via config.
- Always include a learned or cross-encoder re-ranker behind first-stage retrieval.
- Enforce diversification (MMR/dedupe) and category-aware boosting when enabled.
- Citations must include blog title + heading + anchor.

### Indexing & Chunking

- Use heading-based chunking by default with parent-child metadata and anchors; allow swapping to sentence windows via config.
- Enforce token windows (target 200–400) with guardrails and A/B toggles.
- Index products with normalized schema and derived facets (price_band, material_category, color_family, inferred_room).

### Dialog Policy & Tools

- Intents: Advice | ProductRecommendation | Mixed | OOD.
- Tools must be idempotent, stateless, and return structured outputs with source metadata.
- Budget/style/room clarifiers must be context-aware and skippable.

### Evaluation & Non-hardcoding

- Never hard-fix logic to pass specific test cases; tests validate behavior, not string equality.
- Use golden sets with coverage for long-tail, mixed intents, seasonal, multi-constraint conflicts.
- Track metrics: recall@k, NDCG/MRR, answer helpfulness, calibration, tool success.

### Observability & Safety

- Log prompts, tool I/O, decisions, confidence; redact PII/secrets.
- Add guardrails for OOD and safe refusal with helpful re-scope.
- Keep sampling seeds and versions for reproducibility; no hidden state.

### Configuration & Secrets

- Centralize config (YAML/JSON/env) for: data paths, retrieval stack, models, thresholds, clarifier policy.
- Do not commit secrets; load from env or secret manager.

### Performance & Cost

- Cache embeddings, retrieval results, and LLM rewrites when appropriate.
- Batch LLM calls where safe; prefer smaller context windows with focused grounding.
- Support streaming responses and progressive retrieval.

### Code Quality

- High-verbosity, readable code; meaningful names; early returns; handle edge cases first.
- No silent exception swallowing. Log and propagate actionable errors.
- Keep domain constants in configs; avoid magic numbers.

### Environment & Tooling

- Python virtual env under `backend/.venv`. Pin core dependencies; separate dev vs runtime.
- Scripts must be non-interactive and path-agnostic within the repo root.
- Outputs go to `curated_artifacts/` and top-level JSONs with timestamps when relevant.

### File & Path Conventions

- Always resolve blog paths relative to `backend/data/blogs/` and guard against duplicated prefixes.
- Use forward-slash normalization in path joins for cross-platform compatibility.

### Change Management

- Prefer small, well-scoped edits with clear commit messages linked to tasks.
- Keep prompts and policies versioned; note model versions and temperature settings.

### What Not To Do

- Don’t bake business logic into prompt strings without versioning.
- Don’t overfit to single queries or handcrafted tests.
- Don’t rely on unstated global state; pass context explicitly.

Acknowledgements

- Grounded in project reports: `product_analysis_report.json`, `blog_analysis_report.json` and specs in `docs/`.
