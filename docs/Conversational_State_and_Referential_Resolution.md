### Conversational State Management and Referential Resolution (Notes)

Purpose: capture design notes for session context, slot handling, result selection, and referential understanding. This is a planning document for discussion; no implementation yet.

### Goals

- Maintain coherent conversational context across turns without hardcoding domain specifics.
- Support implicit follow-ups (coreference) like "are there any persian?" after "rugs".
- Resolve ordinals and pronouns (e.g., "the second one", "that one") against the latest result list.
- Reset dependent context reliably when top-level intent (e.g., product type) changes with high confidence.
- Preserve determinism and traceability for selections and state transitions.

### Session-scoped state (conceptual)

- Session identity and turn index for ordering.
- Slots: product_type, style, color, budget, dimensions, room, etc., each with value and confidence.
- Filters: metadata filters and retrieval overrides derived from slots.
- Last result set: stably ordered list of product identifiers with ranks and a retrieval fingerprint.
- Selected product: currently referenced product identifier when the user selects one.
- Context stack: lightweight breadcrumb of prior top-level slots for potential restoration.
- Telemetry: last update confidence, policy version, evaluator outcomes.

### Turn pipeline overview

1. Query analysis: extract intent, candidate slot updates, coreference targets, ordinals, topic-shift likelihood, and confidences.
2. State reduction: apply deterministic rules to merge slot updates or request clarification when confidence is borderline.
3. Retrieval planning: choose hybrid retrieval strategy and parameters based on current slots and filters.
4. Retrieval and assembly: produce a stably ordered result set, then apply quality gates and reranking.
5. Referential resolution: map ordinals/pronouns to specific items; update selected product accordingly.
6. Response formation: grounded answer with citations; update telemetry.

### Lifecycle rules and thresholds

- Top-level slot change (e.g., product_type):
  - If confidence ≥ 0.8: clear dependent slots (style, filters), selected product, and last result set; start a fresh context branch.
  - If 0.5–0.8: briefly disambiguate (confirm whether to switch topics) before resetting.
- Slot merging: accept updates when confidence ≥ 0.75; otherwise retain prior values.
- Acceptance gates on results: grounding ≥ 0.8 and coverage ≥ 0.75 before presenting.
- Source diversity: ensure a minimum diversity level (e.g., at least three distinct sources) when applicable.

### Ordinals and pronouns

- Resolve terms like first/second/third/last to indices in the latest non-empty result list with stable ordering.
- For pronouns ("that one", "it"), use the most recent explicit mention or analyzer-provided coreference pointer; only fall back to the top result when uniquely unambiguous.
- If multiple candidate lists exist within a turn, prefer the most recent with non-empty results; otherwise ask for a one-line clarification.

### Result set stability and fingerprinting

- Keep a stable rank-ordered array of product identifiers for each retrieval.
- Compute a retrieval fingerprint representing planner choices (queries, filters, k, rerank policy).
- If the fingerprint changes, retain the selected product only if it still appears in the current list; otherwise clear selection.

### Disambiguation strategy

- Ask concise confirmations when confidence for a top-level slot change is borderline.
- When ordinals are out of range or the list is missing, prompt the user to restate (e.g., "Which item are you referring to?").
- For vague pronouns with multiple candidates, enumerate a short, numbered subset for quick selection.

### API surface (conceptual)

- Create/continue session; accept a user turn; return assistant turn with updated state summary.
- Endpoint for selecting a specific item by list index or identifier.
- Endpoint for retrieving current state snapshot for debugging or observability.

### Storage and TTL

- Use an external store with per-session JSON documents; include TTL (e.g., 30–60 minutes) and soft-restore if the user returns shortly after expiration.
- Keep a rolling summary of past context plus the structured state; avoid resending full transcripts.

### Telemetry and metrics

- Log state deltas, confidences, evaluator scores, and decision thresholds used.
- Track rates of clarifications, resets, and mis-resolutions to fine-tune thresholds via configuration.

### Open questions for discussion

- Slot taxonomy completeness and domain-agnostic defaults.
- Confidence thresholds per slot vs. global defaults.
- How to expose state summaries to the end user (transparency vs. verbosity).
- When to auto-select the top result (if ever) vs. always requiring explicit selection.
