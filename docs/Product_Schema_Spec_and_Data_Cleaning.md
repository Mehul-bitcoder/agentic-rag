## Product Schema Spec (MVP)

Purpose: Define the minimal, reliable schema for indexing and recommendations based on `backend/data/products/BH_PD.xlsx` findings.

### Core fields (required; always populated)

- product_id: maps `base_product_id` (string; unique across variants)
- sku: maps `sku_code` (string; unique)
- title: maps `title` (string)
- description: maps `sku_description` (string)
- detailed_description: maps `detailed_product_description` (string)
- main_category: maps `main_category` (string)
- sub_category: maps `sub_category` (string)
- brand: maps `brand_name` (string)
- mrp_raw: maps `mrp` (string; to be normalized)
- product_url: maps `url` (string; URL)
- image_url: maps `featuredImg` (string; URL)

### Optional fields (nullable; use with guards)

- primary_material: maps `primary_material` (string)
- pattern: maps `pattern` (string)
- colour: maps `colour` (string)
- end_use: maps `end_use` (string)
- manufacture_details: maps `manufacture_details` (string)
- country_of_origin: maps `country_of_origin` (string)
- discount_percentage: maps `discount_percentage` (string|number)

### Derived fields (computed downstream)

- price: numeric parsed from `mrp_raw`
- price_band: enum [budget, mid, premium, luxury] (rule-based buckets)
- material_category: enum (wood, metal, fabric, glass, stone, ceramic, plastic, mixed)
- color_family: enum (neutral, warm, cool, pastel, bold)
- inferred_room: enum (bedroom, living_room, kitchen, bathroom, dining_room, study, balcony, garden, unknown)
- inferred_size: normalized dims where applicable (e.g., rug sizes: 5x8, 8x10; furniture WxDxH)
- reliability_flags: map of attribute→boolean (e.g., size_inferred, room_inferred, price_parsed)

### Identifiers & constraints

- Uniqueness: `sku` unique; `product_id` groups variants.
- Required non-empty: all core fields.
- Type constraints: price numeric ≥ 0; URLs must start with http/https.

### Indexing use

- Full-text: title, description, detailed_description.
- Facets: main_category, sub_category, brand, price_band, material_category, color_family, end_use.
- Filters: price range, brand, material_category, color_family, end_use.
- Ranking features: fit-to-constraints (explicit), availability (future), brand priors (capped), text relevance.

### Acceptance criteria

- 100% of products populate all core fields.
- ≥ 95% parse success for `mrp_raw`→price.
- No invalid URLs in product_url/image_url.
- Derived fields present where computable; missing are explicitly null with reliability flags.

---

## Data Cleaning Plan (Products)

### 1) Price normalization

- Parse `mrp_raw` to numeric `price` (strip currency symbols, commas, spaces; handle ₹, Rs., INR).
- Compute `price_band` using quantiles or business thresholds.
- Flag `price_parsed` reliability.

### 2) Category standardization

- Canonical lists for `main_category`, `sub_category`.
- Map synonyms/typos (e.g., "bed room"→"bedroom") in a dictionary.
- Validate every row maps to a canonical value; else mark unknown.

### 3) Material normalization

- Synonym map (e.g., SS→stainless steel; ply→plywood; engineered wood→engineered_wood).
- Collapse multi-materials to `mixed` and keep first material as `primary_material` when ambiguous.
- Derive `material_category` from normalized `primary_material`.

### 4) Color normalization

- Map `colour` to `color_family` via keyword sets.
- Preserve original `colour` as-is in optional field.

### 5) End-use normalization

- Normalize `end_use` values (e.g., living room vs drawing room).
- Backfill to `inferred_room` via text inference when missing.

### 6) Size/room inference (nullable)

- Regex + heuristic from `title` and `detailed_description` to extract sizes (e.g., 5x8, 60x90 cm) and unify units.
- Infer room from keywords (bedroom, kitchen, balcony...); save to `inferred_room` and set reliability flags.

### 7) Missing/empty fields handling

- Treat empty/"N/A"/"-" as null.
- Do not fabricate values; keep derived fields null when unresolvable.
- Track per-column completeness in a run report.

### 8) Dedupe & integrity checks

- Dedupe by `sku` exact; cluster close duplicates by (product_id, title).
- Validate URLs are reachable format (syntactic check only).

### 9) Logging & QA

- Emit summary: row count, parse errors, normalization stats, completeness deltas, dedupe actions.
- Sample 50 items per category for spot QA.

### Acceptance criteria

- > 98% rows with valid `price` and `price_band`.
- No unrecognized categories post-normalization (or < 1% flagged unknown).
- No crashes on malformed text; all errors captured in logs.
