## Blog Curation & Chunking Spec

Purpose: Curate the 1136 markdown blogs and define chunking for retrieval-ready indexing.

Source: `backend/data/blogs/*.md`  
Corpus report: avg quality ~72; 742 high-quality, 394 medium; 0 duplicate groups (`blog_analysis_report.json`).

### Inclusion policy

- Include all high-quality files (quality_score ≥ 70).
- Include medium-quality files (40–69) with lower-confidence tag; exclude only if manually flagged low-signal or OOD.
- None flagged as low-quality (< 40) in current report.

### Metadata extraction (per document)

- Title (first H1) and headings hierarchy.
- Domain metadata: room_types, styles, materials, colors, budget_indicators, diy_indicators, seasonal, maintenance_level.
- Word count, image count, list count, actionable_score.

### Chunking strategy

- Primary: heading-based chunks (per H2/H3 section) with 10–30% overlap.
- Parent-child: each chunk stores its parent headings path (H1→H2→H3).
- Minimum/maximum tokens: target 200–400 tokens per chunk (merge small adjacent sections; split very large ones).
- Anchors: generate stable anchors from headings (kebab-case) for citations.

### Chunk metadata (per chunk)

- doc_id (file path), title, heading_path, anchor.
- chunk_text, token_count.
- extracted domain metadata inherited + refined (room_types, styles, etc.).
- quality_score (from doc), quality_band (high/medium).

### Citations policy

- Display as: "Title › Heading" and link to anchor when available.
- Each answer should cite 2–4 distinct documents when feasible.

### Quality controls

- Reject chunks under 50 tokens unless they contain critical definitions.
- Deduplicate near-identical chunks by hashing normalized text.
- Flag documents with abnormal metrics (very low headings, no actionable signals) for manual review.

### Evaluation hooks

- Track retrieval recall@k and NDCG on a small labeled set (advice tasks).
- Compare chunking A/B: heading-based vs sentence-window with overlap.

### Acceptance criteria

- 100% of included documents produce ≥ 1 valid chunk.
- All chunks carry heading_path and anchor for citations.
- Mean chunk length within 200–400 tokens; < 5% chunks outside 80–600 tokens.
- No duplicate chunk IDs or empty chunk_text.
