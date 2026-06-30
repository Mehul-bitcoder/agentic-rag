### LLM‑First Principles for a Domain‑Agnostic, Scalable Agent

Purpose: define non-negotiable principles to keep the system truly LLM‑first, zero hardcoding, and highly scalable, while ensuring helpfulness and grounded answers.

### Core tenets

- **Policy in config, not code**: thresholds, acceptance gates, diversity minima, and routing live in YAML/config. Runtime enforces configs; no domain literals in code.
- **Schema‑driven behavior**: the system reads entity/facet schemas from a registry or datastore; the LLM maps user language to schema fields. Code validates types/operations only.
- **LLM‑planned retrieval**: the LLM selects strategy (BM25, dense, RRF, MMR), k, filters, boosts, rerank use, and diversification, producing a machine‑readable plan the runtime executes.
- **Open‑vocabulary slots**: slots are generic facets (string, enum, numeric, embedding) sourced from schema, not hardcoded vocabularies.
- **Disambiguation by LLM**: clarifying questions and resolutions (pronouns, ordinals, anaphora) are authored by the LLM. Code uses confidence gates, not domain heuristics.
- **LLM‑judge for quality**: use an LLM judge for grounding and coverage gates and reranking. Criteria and thresholds are configurable.
- **Ontology from data**: periodically infer facets, value distributions, and synonyms from data using the LLM; update schema/config after review or telemetry gates.
- **Generic state/selection**: maintain stable `last_result_set` and selection by IDs and indices; the system never branches on domain terms.
- **Generic guardrails**: enforce JSON schema, type checks, token/rate limits; reject unsupported facet/operators with typed errors for LLM self‑repair.
- **Observability & learning loops**: log state deltas, confidences, judge scores, and user corrections; tune prompts/policies/config via telemetry, not code.
- **Prompts as assets**: all agent prompts are versioned files, domain hints injected from schema; no inline prompt strings in code.

### “Always show something” principle (helpfulness under data sparsity)

- **Problem**: real catalogs have incomplete fields (e.g., `by_room` sparsely populated). We must still return helpful results.
- **Approach (order of precedence, selected by LLM plan)**:
  - Use requested facet directly if data supports it (e.g., `by_room=bedroom`).
  - If sparse or empty, switch to semantically related signals (title/description embeddings, tags, similar facets like `style`, `material`, `usage`).
  - Fall back to broader category retrieval (e.g., product_type only) with diversification to avoid near-duplicates.
  - As a last resort, return popular/new or exemplar items from the closest category cluster.
- **User experience**: the assistant transparently notes when a facet is sparsely populated and explains how it broadened the search, while still presenting results.
- **Determinism**: each step is captured in the retrieval plan fingerprint; results are stably ordered and auditable.

### Missing products and smart alternatives

- **Problem**: user asks for items not present (e.g., office chairs) while catalog has related items (e.g., study tables, other chair types).
- **Behavior**:
  - Detect absence with a schema‑aware, recall‑oriented retrieval; if scarce, classify as “insufficient inventory”.
  - The assistant states the unavailability succinctly and proposes the nearest alternatives by product family/category similarity (embedding + taxonomy), not hardcoded mappings.
  - Alternatives are grounded to available products with clear rationale (e.g., functional similarity, complementary use).
- **LLM role**: select alternative families and compose helpful, honest prose; code executes the plan and validates types.

### Knowledge engine priority: blogs as primary grounding

- **Principle**: knowledge grounding is the primary engine. Product suggestions are secondary.
- **Behavior**:
  - For explanatory questions and how‑to guidance, the assistant synthesizes answers grounded in blog content and returns citations (blog IDs/links, section references) in every factual claim.
  - GPT‑4o‑mini may use its reasoning and prose style, but factual content must map to retrieved blog passages; evaluator checks grounding and coverage.
  - Product suggestions are presented as optional, context‑aware recommendations linked to the user’s intent, never as a replacement for knowledge grounding.

### No hardcoding guarantee

- No domain literals or if/else on terms like bedroom, rugs, bathroom. All domain behavior emerges from the schema, data, and prompts.
- Disambiguation, query expansion, and strategy selection are delegated to the LLM within configurable confidence thresholds and quality gates.

### Transparency and user trust

- Briefly explain broadening or fallback decisions when data is sparse or categories are missing.
- Provide citations to blogs for claims and link products to their metadata sources.

### Open questions for discussion

- How to tune precedence across facets (schema weights vs. learned via telemetry)?
- When to auto‑broaden silently vs. ask a clarifying question?
- Thresholds for declaring “insufficient inventory” vs. “show nearby alternatives”.
- Preferred format for citations (inline markers vs. end‑of‑answer list).
