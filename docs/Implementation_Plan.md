# Agentic RAG Implementation Plan - Domain-Agnostic Architecture

## Document Version: 1.0 (LOCKED)

**Last Updated**: October 1, 2025  
**Status**: Ready for Implementation

---

## Executive Summary

This document outlines the complete implementation plan for a **domain-agnostic, LLM-driven agentic RAG system**. The architecture is designed to be reusable across any domain by changing only configuration files, prompts, and data—**zero code changes**.

### Core Principles

1. **100% LLM-Driven Decisions**: All reasoning, planning, analysis, evaluation, and refinement performed by GPT-4
2. **Zero Hardcoding**: No hardcoded domain logic (entity lists, intent categories, filters, strategies)
3. **Config-Driven Architecture**: Domain-specific behavior defined in YAML/JSON configs
4. **Domain Agnostic Core**: Same codebase works for home decor, legal research, medical, e-commerce, etc.
5. **Telemetry-Based Learning**: Continuous improvement via policy/threshold updates (no RL/fine-tuning)

#### Cross-References

- See `docs/LLM_First_Principles.md` for zero-hardcoding, policy-in-config, and the "always show something" precedence approach for sparse data and missing products (LLM-planned alternatives).
- See `docs/Conversational_State_and_Referential_Resolution.md` for session context, slot lifecycle, and referential resolution guidelines used across phases.

---

## System Architecture Overview

### Agentic Pipeline

```
User Query
    ↓
Agent Interface (Orchestrator)
    ↓
Query Analyzer (LLM) → Intent, Entities, Complexity, Subqueries
    ↓
Smart Query Generator (LLM) → Retrieval query variants
    ↓
Task Orchestrator (LLM) → Workflow plan, tool selection
    ↓
Retrieval Planner (LLM) → Strategy (BM25/Dense/Hybrid), filters, reranking
    ↓
Information Retriever → Execute hybrid search
    ↓
Context Assembler (LLM) → Curate chunks, manage citations
    ↓
LLM Generator → Generate grounded answer
    ↓
Response Evaluator (LLM) → Grade quality (accept/refine decision)
    ↓
Response Refiner (LLM) → Improve based on feedback
    ↓
Final Answer + Citations
```

### What Changes Per Domain

| Component                 | Domain-Agnostic (Reusable)      | Domain-Specific (Config)        |
| ------------------------- | ------------------------------- | ------------------------------- |
| **Agent Logic**           | ✅ All agent orchestration code | ❌ Never changes                |
| **Prompt Templates**      | ✅ Rendering engine             | ✅ Prompts in YAML files        |
| **Entity Extraction**     | ✅ LLM extraction logic         | ✅ Entity examples in schema    |
| **Intent Classification** | ✅ LLM classification logic     | ✅ Intent examples in schema    |
| **Retrieval Strategy**    | ✅ Strategy selection logic     | ✅ Capabilities config          |
| **Filter Building**       | ✅ Filter construction logic    | ✅ Field mappings in config     |
| **Data**                  | ✅ Storage interfaces           | ✅ Curated artifacts per domain |

---

## Project Structure

```
agentic-rag/
├── backend/
│   ├── core/                          # 100% Domain-Agnostic
│   │   ├── llm/
│   │   │   ├── __init__.py
│   │   │   ├── client.py             # LLM abstraction (OpenAI, Anthropic, etc.)
│   │   │   ├── schemas.py            # Output schema definitions
│   │   │   └── prompt_renderer.py    # Jinja2 template rendering
│   │   ├── config/
│   │   │   ├── __init__.py
│   │   │   ├── loader.py             # YAML/JSON config loader
│   │   │   ├── domain_config.py      # DomainConfig class
│   │   │   └── validator.py          # Pydantic schema validation
│   │   ├── agents/
│   │   │   ├── __init__.py
│   │   │   ├── base.py               # BaseAgent abstract class
│   │   │   ├── interface.py          # AgentInterface (orchestrator)
│   │   │   ├── query_analyzer.py     # Query analysis agent
│   │   │   ├── query_generator.py    # Smart query generation
│   │   │   ├── task_orchestrator.py  # Workflow planning
│   │   │   ├── retrieval_planner.py  # Strategy selection
│   │   │   ├── information_retriever.py  # Retrieval execution
│   │   │   ├── context_assembler.py  # Context curation
│   │   │   ├── generator.py          # Answer generation
│   │   │   ├── evaluator.py          # Quality grading
│   │   │   └── refiner.py            # Answer refinement
│   │   ├── retrieval/
│   │   │   ├── __init__.py
│   │   │   ├── vector_store.py       # Vector store interface
│   │   │   ├── document_store.py     # Document store interface
│   │   │   ├── engines.py            # BM25, Dense, Hybrid engines
│   │   │   ├── reranker.py           # LLM-judge reranking
│   │   │   └── diversifier.py        # MMR diversification
│   │   ├── observability/
│   │   │   ├── __init__.py
│   │   │   ├── logger.py             # Structured logging
│   │   │   ├── metrics.py            # Telemetry collection
│   │   │   └── tracer.py             # Agent execution tracing
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── helpers.py            # Common utilities
│   ├── domains/                       # Domain-Specific Configs
│   │   ├── home_decor/
│   │   │   ├── schema.yaml           # Entity/intent examples
│   │   │   ├── prompts/
│   │   │   │   ├── query_analyzer.yaml
│   │   │   │   ├── query_generator.yaml
│   │   │   │   ├── task_orchestrator.yaml
│   │   │   │   ├── retrieval_planner.yaml
│   │   │   │   ├── context_assembler.yaml
│   │   │   │   ├── generator.yaml
│   │   │   │   ├── evaluator.yaml
│   │   │   │   └── refiner.yaml
│   │   │   ├── retrieval/
│   │   │   │   └── config.yaml       # Retrieval capabilities
│   │   │   └── examples.yaml         # Domain-specific examples
│   │   └── [future_domains]/
│   ├── data/                          # Domain-Specific Data
│   │   └── home_decor/
│   │       └── artifacts/
│   │           ├── curated_blogs.json
│   │           ├── blog_chunks.json
│   │           ├── products.json
│   │           └── embeddings/
│   ├── scripts/                       # Data processing (parameterized)
│   │   ├── embed_documents.py
│   │   ├── index_documents.py
│   │   └── validate_config.py
│   ├── tests/
│   │   ├── unit/                      # Per-agent tests
│   │   ├── integration/               # End-to-end tests
│   │   └── domain/                    # Domain-specific tests
│   └── api/                           # REST API (optional)
│       ├── server.py
│       └── routes.py
├── docs/
│   ├── Agentic_RAG_Components_Map.md
│   ├── Project_Summary_Context.md
│   ├── Implementation_Plan.md        # This document
│   └── Domain_Creation_Guide.md      # How to add new domains
├── requirements.txt
└── README.md
```

---

## Phase-by-Phase Implementation Plan

### **Phase 0: Foundation & Infrastructure** (Week 1)

**Goal**: Establish domain-agnostic foundation that all agents will use

#### Tasks

**1. LLM Client Abstraction** (`core/llm/client.py`)

- **Purpose**: Unified interface for LLM interactions with structured output support
- **Features**:
  - Support multiple providers (OpenAI, Anthropic, etc.)
  - Structured JSON output enforcement (JSON mode or function calling)
  - Temperature, max tokens, top-p configuration per call
  - Token usage tracking
  - Retry logic with exponential backoff
- **Zero Domain Knowledge**: Pure LLM interaction layer
- **Testing**: Mock LLM responses, test JSON schema enforcement

**2. Prompt Template Renderer** (`core/llm/prompt_renderer.py`)

- **Purpose**: Render Jinja2 templates with domain config injection
- **Features**:
  - Load templates from YAML files
  - Inject domain-specific examples
  - Variable substitution
  - Template validation
- **Testing**: Template rendering with sample configs

**3. Domain Config Loader** (`core/config/loader.py`)

- **Purpose**: Load all domain configurations (schema, prompts, retrieval policies)
- **Features**:
  - YAML/JSON parsing
  - Config validation (Pydantic schemas)
  - Hot-reload support (development)
  - Environment-specific overrides
- **Testing**: Load valid/invalid configs, test validation

**4. Base Agent Class** (`core/agents/base.py`)

- **Purpose**: Abstract base class for all agents with standard patterns
- **Features**:
  - LLM client injection
  - Config access (prompts, thresholds, model settings)
  - Telemetry hooks (pre/post execution)
  - Error handling and logging
  - Standard `execute(inputs) -> outputs` interface
- **Testing**: Mock agent implementation, test telemetry

**5. Observability Infrastructure** (`core/observability/`)

- **Purpose**: Structured logging, metrics, and tracing
- **Features**:
  - Agent execution traces (step-by-step)
  - Token usage tracking (cost estimation)
  - Performance metrics (latency per agent)
  - Quality metrics (scores, acceptance rates)
  - Export to JSON/logging systems
- **Testing**: Mock metrics collection

**Deliverables**:

- ✅ LLM client with structured output
- ✅ Config loader with validation
- ✅ BaseAgent abstract class
- ✅ Observability framework
- ✅ Unit tests for all foundation components

**Dependencies**: None (starting point)

---

### **Phase 1: Analysis & Planning Agents** (Week 2-3)

**Goal**: Implement agents that analyze queries and plan workflows

**Build Order** (respects dependencies):

1. Query Analyzer (no dependencies)
2. Smart Query Generator (uses Query Analyzer output)
3. Task Orchestrator (uses Query Analyzer output)
4. Retrieval Planner (uses Task Orchestrator output)

---

#### **1.1 Query Analyzer** (Week 2, Days 1-3)

**File**: `core/agents/query_analyzer.py`

**Purpose**: Extract intent, entities, subqueries, and complexity score from user query

**LLM-Driven Logic**:

- **Intent Classification**: LLM decides intent (ADVICE, PRODUCT, MIXED, OOD) based on config examples
- **Entity Extraction**: LLM extracts entities without hardcoded lists; uses schema examples as hints
- **Complexity Scoring**: LLM assigns 0-1 score based on query characteristics
- **Subquery Decomposition**: LLM breaks down complex queries

**Inputs**:

```yaml
query: string
conversation_history: array of messages
```

**Outputs**:

```yaml
intent: string (e.g., "ADVICE", "PRODUCT_RECOMMENDATION")
entities:
  discovered: array of {type, value, attributes}
subqueries: array of strings
complexity_score: number (0-1)
reasoning: string (why LLM chose this analysis)
```

**Config Requirements** (`domains/home_decor/prompts/query_analyzer.yaml`):

```yaml
analysis_template: |
  Domain: {{ domain_name }}

  Entity examples (not exhaustive):
  {{ entity_examples }}

  Intent examples:
  {{ intent_examples }}

  Past analyses:
  {{ examples }}

  User query: {{ query }}
  History: {{ history }}

  Extract: intent, entities, subqueries, complexity, reasoning

examples:
  - query: "Modern sofa for small living room under $500"
    analysis:
      intent: "PRODUCT_RECOMMENDATION"
      entities:
        discovered:
          - type: "room"
            value: "living room"
            attributes: ["small"]
          - type: "product"
            value: "sofa"
          - type: "style"
            value: "modern"
          - type: "budget"
            value: 500
            operator: "max"
      complexity_score: 0.3
```

**Testing**:

- Intent classification accuracy (ADVICE vs PRODUCT vs MIXED)
- Entity extraction without hardcoded lists
- Complexity scoring (simple=0.2, complex=0.8)
- Multi-turn context handling
- Domain independence (test with home decor + hypothetical legal domain)

**Deliverables**:

- ✅ Query Analyzer agent
- ✅ Home decor config with examples
- ✅ Unit tests + integration tests

---

#### **1.2 Smart Query Generator** (Week 2, Days 4-5)

**File**: `core/agents/query_generator.py`

**Purpose**: Generate optimized retrieval queries targeting different aspects of user intent

**LLM-Driven Logic**:

- **Query Expansion**: LLM generates synonyms, paraphrases, broader/specific variants
- **Intent Preservation**: Ensures expanded queries maintain original intent
- **Tiered Queries**: Specific → Broad → Fallback for zero-result handling
- **Contextual Intelligence**: Uses conversation history to enhance queries

**Inputs**:

```yaml
query: string
analyzed_query: object (from Query Analyzer)
```

**Outputs**:

```yaml
primary_query: string (most specific)
broad_queries: array of strings
specific_queries: array of strings
related_queries: array of strings
reasoning: string (why these queries work)
```

**Example LLM Decision**:

```
Input: "teenage bedroom ideas"
Output:
  primary_query: "teenage bedroom design ideas"
  broad_queries: ["bedroom ideas", "room design inspiration"]
  specific_queries: ["teenage bedroom ideas", "teen room decor"]
  related_queries: ["bedroom makeover for teens", "modern teenage bedroom"]
  reasoning: "Primary captures exact intent. Broad finds general bedroom content. Specific targets teen-focused articles. Related covers makeovers and modern styles."
```

**Config Requirements** (`domains/home_decor/prompts/query_generator.yaml`):

```yaml
expansion_template: |
  User query: {{ query }}
  Analysis: {{ analyzed_query }}

  Generate 4-6 retrieval queries covering:
  1. Core intent (what user really wants)
  2. Broader searches (general topics)
  3. Specific searches (exact phrases)
  4. Related concepts (associated topics)

synonym_hints:
  bedroom: ["bedroom", "room", "chamber"]
  ideas: ["ideas", "inspiration", "designs", "concepts"]
  teenage: ["teenage", "teen", "youth"]
```

**Testing**:

- Synonym handling ("teenage" → "teen" → "youth")
- Intent preservation (ADVICE queries stay informational)
- Tiered query generation (specific → broad)
- Domain independence

**Deliverables**:

- ✅ Query Generator agent
- ✅ Config with expansion templates
- ✅ Tests for query quality

---

#### **1.3 Task Orchestrator** (Week 3, Days 1-2)

**File**: `core/agents/task_orchestrator.py`

**Purpose**: Plan workflow execution—which tools, what order, parallel vs sequential

**LLM-Driven Logic**:

- **Tool Selection**: LLM chooses tools from config-defined registry
- **Execution Planning**: Decides single-step vs multi-step workflows
- **Parallelization**: Identifies independent tasks that can run concurrently
- **Workflow Reasoning**: Explains why this plan is optimal

**Inputs**:

```yaml
analyzed_query: object
available_tools: object (from config)
```

**Outputs**:

```yaml
steps: array of {tool, purpose, inputs, needs_context}
parallelizable: boolean
reasoning: string
```

**Example LLM Decision**:

```
Query: "I need bedroom furniture and design tips"
Plan:
  steps:
    - tool: blog_retriever
      purpose: "Get design tips and inspiration"
      parallelizable: true
    - tool: product_search
      purpose: "Find bedroom furniture"
      parallelizable: true
  reasoning: "MIXED intent requires both advice and products. These tools can run in parallel since they're independent."
```

**Config Requirements** (`domains/home_decor/retrieval/config.yaml`):

```yaml
tools:
  blog_retriever:
    purpose: "Retrieve design advice, how-tos, inspiration"
    best_for: ["ADVICE", "MIXED"]

  product_search:
    purpose: "Search product catalog"
    best_for: ["PRODUCT_RECOMMENDATION", "MIXED"]

  facet_suggestor:
    purpose: "Suggest clarifying questions"
    best_for: ["Under-specified queries"]
```

**Testing**:

- Single-step plans (simple queries)
- Multi-step plans (complex queries)
- Tool selection based on intent
- Parallel execution detection

**Deliverables**:

- ✅ Task Orchestrator agent
- ✅ Tool registry config
- ✅ Tests for plan generation

---

#### **1.4 Retrieval Planner** (Week 3, Days 3-5)

**File**: `core/agents/retrieval_planner.py`

**Purpose**: Select optimal retrieval strategy (BM25/Dense/Hybrid), filters, reranking

**LLM-Driven Logic**:

- **Method Selection**: LLM chooses BM25 (keyword), Dense (semantic), or Hybrid based on query type
- **Filter Building**: LLM converts entities to database filters
- **Reranking Decision**: Decides if LLM-judge reranking is needed
- **Query Expansion Toggle**: Enables multi-query retrieval if beneficial
- **Parameter Tuning**: Selects k, mmr_lambda, judge_top_k

**Inputs**:

```yaml
analyzed_query: object
task_plan: object
capabilities: object (available retrieval methods)
```

**Outputs**:

```yaml
method: string (BM25|Dense|Hybrid)
k: integer (initial retrieval count)
filters: array of {field, operator, value}
rerank: string or null (none|llm_judge)
rerank_k: integer
query_expansion: boolean
diversification: object or null
final_k: integer
reasoning: string
```

**Example LLM Decision**:

```
Query: "modern bedroom ideas"
Strategy:
  method: Hybrid
  k: 50
  filters: []
  rerank: llm_judge
  rerank_k: 20
  query_expansion: true
  diversification: {method: mmr, lambda: 0.7}
  final_k: 10
  reasoning: "Hybrid handles both semantic ('modern') and keyword ('bedroom ideas'). Query expansion helps find varied content. LLM-judge reranking ensures top quality. MMR prevents redundant results."
```

**Config Requirements** (`domains/home_decor/retrieval/config.yaml`):

```yaml
capabilities:
  methods:
    bm25:
      description: "Keyword-based, exact term matching"
      best_for: "Product names, SKUs, specific features"

    dense:
      description: "Semantic similarity, meaning-based"
      best_for: "Conceptual queries, paraphrased questions"

    hybrid:
      description: "Combines BM25 + Dense with RRF fusion"
      best_for: "Complex queries needing precision and recall"

  reranking:
    llm_judge:
      modes: [pairwise, listwise]
      cost: medium
      quality: excellent

  diversification:
    mmr:
      description: "Balance relevance and diversity"
      lambda_range: [0.5, 0.9]
```

**Filter Building Example**:

```
Entities: [{type: "room", value: "bedroom"}, {type: "budget", value: 500, operator: "max"}]

LLM Generates Filters:
[
  {field: "metadata.room_types", operator: "contains", value: "bedroom"},
  {field: "price", operator: "lte", value: 500}
]
```

**Testing**:

- Strategy selection per query type (keyword → BM25, semantic → Dense)
- Filter generation from entities
- Reranking decision logic
- Query expansion triggers
- Domain independence

**Deliverables**:

- ✅ Retrieval Planner agent
- ✅ Capabilities config
- ✅ Tests for strategy selection

**Dependencies**: Query Analyzer, Task Orchestrator

---

### **Phase 2: Retrieval & Storage** (Week 4-5)

**Goal**: Implement storage and retrieval execution

**Build Order**:

1. Storage interfaces (Vector Store, Document Store) - parallel
2. Retrieval engines (BM25, Dense, Hybrid)
3. Information Retriever agent

---

#### **2.1 Vector Store Interface** (Week 4, Days 1-2)

**File**: `core/retrieval/vector_store.py`

**Purpose**: Abstract interface for vector storage (Weaviate, Qdrant, Pinecone)

**Features**:

- Dense vector search
- Metadata filtering
- Hybrid search support (if native)
- Batch operations
- Index management

**Interface Design**:

```python
class VectorStore (abstract):
    def search(query_vector, k, filters) -> list
    def search_hybrid(query_text, query_vector, k, filters, alpha) -> list
    def add(documents, embeddings, metadata)
    def delete(document_ids)
    def get_stats() -> dict
```

**Implementation Choice**: **Qdrant** (OSS, hybrid search, metadata filtering)

**Testing**:

- Vector similarity search
- Metadata filtering
- Hybrid search with alpha blending
- Batch operations

---

#### **2.2 Document Store Interface** (Week 4, Days 1-2)

**File**: `core/retrieval/document_store.py`

**Purpose**: Store original chunks with metadata and citations

**Features**:

- CRUD operations (get, add, update, delete)
- Metadata indexing
- Citation management
- Version control (optional)

**Implementation Choice**: JSON files for MVP, migrate to PostgreSQL/MongoDB for production

**Testing**:

- Document retrieval by ID
- Batch operations
- Metadata queries

---

#### **2.3 Retrieval Engines** (Week 4, Days 3-5)

**File**: `core/retrieval/engines.py`

**Purpose**: Execute BM25, Dense, and Hybrid searches

**Components**:

**BM25 Engine**:

- Keyword-based retrieval
- Field boosting (title: 2.0, heading: 1.5)
- TF-IDF scoring

**Dense Engine**:

- Embedding-based similarity
- Cosine/dot-product similarity
- Top-k retrieval

**Hybrid Engine**:

- Combines BM25 + Dense
- Reciprocal Rank Fusion (RRF) merging
- Configurable alpha blending

**RRF Fusion Formula**:

```
RRF_score(doc) = Σ (1 / (k + rank_i))
where k=60 (constant), rank_i is position in each result list
```

**Testing**:

- BM25 retrieval quality
- Dense retrieval quality
- RRF fusion correctness
- Field boosting effectiveness

---

#### **2.4 LLM-Judge Reranker** (Week 5, Days 1-2)

**File**: `core/retrieval/reranker.py`

**Purpose**: GPT-4 reranks retrieved candidates for better relevance

**LLM-Driven Logic**:

- **Pairwise Mode**: Compare pairs, select winner, bubble sort
- **Listwise Mode**: Rank entire list at once (faster, cheaper)
- **Reasoning**: LLM explains relevance decisions

**Inputs**:

```yaml
query: string
candidates: array of {id, title, snippet}
k: integer (final count)
mode: pairwise|listwise
```

**Outputs**:

```yaml
ranked_ids: array of integers (reordered candidate IDs)
reasoning: string (optional)
```

**Listwise Prompt Example**:

```
Query: "modern bedroom ideas"

Passages:
[0] Title: "10 Modern Bedroom Design Ideas"
    Snippet: "Transform your bedroom with these contemporary design tips..."

[1] Title: "Living Room Inspiration"
    Snippet: "Create a modern living space with..."

[2] Title: "Bedroom Decor Tips"
    Snippet: "Classic bedroom decorating advice..."

Rank by relevance to the query. Return IDs as JSON array.
Example: [0, 2, 1]
```

**Testing**:

- Reranking quality (relevance improvement)
- Pairwise vs listwise comparison
- Cost/latency trade-offs

---

#### **2.5 Information Retriever Agent** (Week 5, Days 3-5)

**File**: `core/agents/information_retriever.py`

**Purpose**: Execute retrieval using strategies from Retrieval Planner

**Features**:

- Multi-query execution (from Query Generator)
- Strategy-based search (BM25/Dense/Hybrid)
- Filter application
- Reranking execution
- Deduplication
- Fallback logic (relax filters if zero results)

**Inputs**:

```yaml
retrieval_strategy: object
queries: array of strings
```

**Outputs**:

```yaml
retrieved_chunks: array of {id, content, title, citation, metadata}
diagnostics:
  total_hits: integer
  unique_hits: integer
  queries_executed: integer
  zero_result_queries: array
```

**Fallback Strategy**:

1. Try with all filters
2. If < 5 results, relax non-critical filters
3. If still < 5, try broader queries
4. If still < 5, escalate to orchestrator

**Testing**:

- Multi-query retrieval
- Filter application
- Deduplication
- Fallback logic
- Strategy execution (BM25, Dense, Hybrid)

**Deliverables (Phase 2)**:

- ✅ Vector Store + Document Store
- ✅ BM25, Dense, Hybrid engines
- ✅ LLM-Judge reranker
- ✅ Information Retriever agent
- ✅ Integration tests with Phase 1

**Dependencies**: Retrieval Planner, Query Generator

---

### **Phase 3: Context Assembly & Generation** (Week 6)

**Goal**: Curate retrieved chunks and generate grounded answers

---

#### **3.1 Context Assembler Agent** (Week 6, Days 1-3)

**File**: `core/agents/context_assembler.py`

**Purpose**: LLM curates retrieved chunks into optimal context window

**LLM-Driven Logic**:

- **Chunk Selection**: LLM picks most relevant chunks within token budget
- **Deduplication**: Removes redundant information
- **Source Diversity**: Ensures minimum unique sources (e.g., ≥3)
- **Ordering**: Logical arrangement for comprehension
- **Citation Management**: Maps chunks to citation labels

**Inputs**:

```yaml
retrieved_chunks: array of {id, content, title, citation, token_count}
query: string
max_tokens: integer (default: 4000)
```

**Outputs**:

```yaml
context: string (assembled text)
citations: array of citation objects
selected_chunk_ids: array of integers
reasoning: string
estimated_tokens: integer
unique_sources: integer
```

**LLM Prompt Example**:

```
Query: "modern bedroom ideas"

Retrieved chunks:
[0] Source: Blog A | "10 Modern Bedroom Ideas" | ~200 tokens
[1] Source: Blog A | "Modern Bedroom Colors" | ~180 tokens
[2] Source: Blog B | "Contemporary Design Tips" | ~220 tokens
[3] Source: Blog C | "Small Bedroom Ideas" | ~190 tokens

Token budget: 800

Select chunks that:
- Maximize answerability
- Ensure ≥3 unique sources
- Stay within budget
- Avoid redundancy

Return: {selected_chunk_ids, reasoning, estimated_tokens}
```

**Config Requirements**:

```yaml
max_context_tokens: 4000
source_diversity_min: 3
dedup_threshold: 0.85 # Semantic similarity threshold for dedup
```

**Testing**:

- Token budget adherence
- Source diversity enforcement
- Deduplication effectiveness
- Chunk ordering quality

---

#### **3.2 LLM Generator Agent** (Week 6, Days 4-5)

**File**: `core/agents/generator.py`

**Purpose**: Generate grounded answer from assembled context

**LLM-Driven Logic**:

- **Grounded Generation**: Strictly use provided context
- **Citation Integration**: Inline citations where claims are grounded
- **Style Adaptation**: Configurable tone (advice vs product recommendations)
- **Limitation Acknowledgment**: State when context lacks information

**Inputs**:

```yaml
assembled_context: string
query: string
citations: array
style: string (advice|product|mixed)
```

**Outputs**:

```yaml
answer: string (with inline citations)
inline_citations: array of citation labels used
grounding_warnings: array (if any ungrounded claims detected)
```

**Generation Prompt Example**:

```
Context:
[1] Modern bedroom ideas include minimalist furniture...
[2] Color palettes for contemporary bedrooms often use neutrals...
[3] Small bedrooms benefit from multifunctional furniture...

Query: "modern bedroom ideas for small spaces"

Instructions:
- Answer strictly using the context
- Include inline citations like [1]
- Use helpful, concise tone
- If context lacks info, state "I don't have information about..."

Generate answer:
```

**Config Requirements** (`domains/home_decor/prompts/generator.yaml`):

```yaml
generation_template: |
  Context: {{ context }}
  Query: {{ query }}

  Answer strictly from context. Include citations [N].
  Style: {{ style }}

style_presets:
  advice:
    tone: "helpful, informative, conversational"
    focus: "how-to, tips, inspiration"

  product:
    tone: "concise, descriptive, comparison-friendly"
    focus: "features, specs, recommendations"

model_config:
  temperature: 0.7
  max_tokens: 500
  top_p: 0.95
```

**Testing**:

- Grounding accuracy (no hallucinations)
- Citation integration
- Style adherence
- Limitation acknowledgment

**Deliverables (Phase 3)**:

- ✅ Context Assembler agent
- ✅ LLM Generator agent
- ✅ End-to-end retrieval → generation pipeline
- ✅ Integration tests

**Dependencies**: Information Retriever

---

### **Phase 4: Quality Control & Refinement** (Week 7)

**Goal**: Self-grading and iterative improvement

---

#### **4.1 Response Evaluator Agent** (Week 7, Days 1-3)

**File**: `core/agents/evaluator.py`

**Purpose**: LLM grades answer quality and decides accept/refine action

**LLM-Driven Logic**:

- **Grounding Score**: How well answer is supported by context (0-1)
- **Coverage Score**: How completely query is answered (0-1)
- **Citation Quality**: All claims properly cited
- **Hallucination Detection**: Identify unsupported claims
- **Improvement Notes**: Specific suggestions for refinement

**Inputs**:

```yaml
answer: string
context: string
query: string
citations: array
```

**Outputs**:

```yaml
grounding_score: number (0-1)
coverage_score: number (0-1)
citation_quality: number (0-1)
action: accept|refine
improvement_notes: array of strings
reasoning: string
```

**Evaluation Prompt Example**:

```
Query: "modern bedroom ideas for small spaces"

Context: [provided chunks]

Generated Answer: "Modern bedroom ideas include..."

Grade this answer:
1. Grounding (0-1): Is every claim supported by context?
2. Coverage (0-1): Does it fully answer the query?
3. Citation Quality (0-1): Are all sources properly cited?

Identify any hallucinations or missing citations.
Suggest specific improvements.

Return structured JSON.
```

**Acceptance Gate** (from config):

```yaml
thresholds:
  grounding_min: 0.8
  coverage_min: 0.75
  citation_min: 0.7

action: accept if (grounding >= 0.8 AND coverage >= 0.75) else refine
```

**Testing**:

- Grounding score accuracy (detect hallucinations)
- Coverage score accuracy
- Accept/refine decision logic
- Improvement note quality

---

#### **4.2 Response Refiner Agent** (Week 7, Days 4-5)

**File**: `core/agents/refiner.py`

**Purpose**: LLM improves answer based on evaluator feedback

**LLM-Driven Logic**:

- **Targeted Refinement**: Only fix issues identified in notes
- **Grounding Preservation**: Don't introduce new hallucinations
- **Citation Addition**: Add missing citations
- **Coverage Improvement**: Address unanswered aspects

**Inputs**:

```yaml
answer: string
evaluation: object (scores + notes)
context: string
query: string
```

**Outputs**:

```yaml
refined_answer: string
improvements_applied: array
refinement_reasoning: string
```

**Refinement Prompt Example**:

```
Original Answer: "Modern bedroom ideas include..."

Evaluation Notes:
- "Claim about 'neutral colors' lacks citation"
- "Doesn't address small space aspect fully"
- Grounding: 0.65, Coverage: 0.70

Context: [same context]

Improve the answer:
1. Add citation for neutral colors
2. Expand on small space solutions
3. Preserve correct content
4. Don't add unsupported claims

Return refined answer.
```

**Config Requirements**:

```yaml
max_refine_passes: 2
rewrite_aggressiveness: low # low|medium|high
preserve_correct_content: true
```

**Testing**:

- Citation addition
- Coverage improvement
- Grounding preservation (no new hallucinations)
- Iterative refinement (2-pass)

**Deliverables (Phase 4)**:

- ✅ Response Evaluator agent
- ✅ Response Refiner agent
- ✅ Quality feedback loop
- ✅ Integration tests

**Dependencies**: LLM Generator

---

### **Phase 5: Agent Interface (Orchestrator)** (Week 8)

**Goal**: Tie all agents together into cohesive pipeline

---

#### **5.1 Agent Interface** (Week 8, Days 1-5)

**File**: `core/agents/interface.py`

**Purpose**: Main orchestrator coordinating all agents

**Features**:

- **Agent Initialization**: Load all agents with domain config
- **Pipeline Execution**: Step-by-step agent coordination
- **Fast/Quality Path Routing**: Based on complexity score
- **Error Handling**: Fallback strategies, retry logic
- **Telemetry Aggregation**: Collect metrics from all agents
- **Conversation State**: Manage multi-turn context

**Pipeline Flow**:

```
1. Query Analyzer → analyzed_query
2. Query Generator → queries
3. Task Orchestrator → task_plan
4. Retrieval Planner → strategy
5. Information Retriever → chunks
6. Context Assembler → context
7. LLM Generator → answer
8. Response Evaluator → evaluation
9. Response Refiner (if needed) → refined_answer
10. Return final response + diagnostics
```

**Fast Path vs Quality Path**:

```
complexity_score < 0.45:
  Fast Path:
    - Single query (no expansion)
    - Hybrid search (k=20, no rerank)
    - Skip diversification
    - Single-pass generation
    - Skip refinement

complexity_score >= 0.45:
  Quality Path:
    - Multi-query expansion
    - Hybrid search (k=100) + LLM-judge rerank
    - MMR diversification
    - Multi-pass generation
    - Evaluator + Refiner loop
```

**Inputs**:

```yaml
user_query: string
conversation_history: array (optional)
domain: string (e.g., "home_decor")
options:
  force_quality_path: boolean
  max_tokens: integer
  temperature_override: number
```

**Outputs**:

```yaml
answer: string
citations: array
diagnostics:
  intent: string
  complexity_score: number
  path_taken: fast|quality
  retrieval_strategy: string
  chunks_retrieved: integer
  chunks_used: integer
  evaluation_scores: object
  total_tokens: integer
  total_latency_ms: integer
  agent_timings: object
```

**Error Handling**:

- LLM failures → retry with exponential backoff
- Zero retrieval results → relax filters, try broader queries
- Evaluation failure → accept answer with warning
- Refiner failure → return original answer

**Testing**:

- End-to-end pipeline (simple query)
- End-to-end pipeline (complex query)
- Fast path routing
- Quality path routing
- Error recovery
- Multi-turn conversations
- Telemetry collection

**Deliverables (Phase 5)**:

- ✅ Agent Interface orchestrator
- ✅ Full pipeline integration
- ✅ Fast/quality path logic
- ✅ Error handling
- ✅ End-to-end tests

**Dependencies**: All agents from Phases 1-4

---

### **Phase 6: Home Decor Domain Configuration** (Week 9)

**Goal**: Create complete config for home decor domain

---

#### **6.1 Domain Schema** (Days 1-2)

**File**: `domains/home_decor/schema.yaml`

**Contents**:

```yaml
domain_name: home_decor
description: "Home decoration, interior design, furniture, and styling"

entity_examples:
  room_types:
    - "living room"
    - "bedroom"
    - "kitchen"
    - "bathroom"
    note: "LLM can extract others not listed"

  styles:
    - "modern"
    - "minimalist"
    - "rustic"
    - "industrial"
    note: "Examples only; LLM infers from context"

  materials:
    - "wood"
    - "metal"
    - "fabric"
    - "glass"

  colors:
    - "neutral"
    - "bold"
    - "pastel"

  budget_bands:
    type: "numeric with operators"
    examples:
      - "under $500"
      - "between $200 and $800"
      - "affordable"
      - "luxury"

intent_examples:
  - name: "ADVICE"
    description: "Design guidance, styling tips, how-to questions"
    examples:
      - "How to decorate a small bedroom?"
      - "Color schemes for modern living rooms"

  - name: "PRODUCT_RECOMMENDATION"
    description: "Specific product search and recommendations"
    examples:
      - "Modern sofas under $1000"
      - "Best dining tables for small spaces"

  - name: "MIXED"
    description: "Combination of advice and product needs"
    examples:
      - "I need bedroom furniture and design tips"

  - name: "OOD"
    description: "Out-of-domain queries"
    examples:
      - "How to cook pasta?"
      - "What's the weather today?"

complexity_indicators:
  simple: ["single product", "clear constraints", "one room"]
  complex: ["multiple rooms", "vague requirements", "design + products"]
```

---

#### **6.2 Agent Prompts** (Days 2-4)

**Create prompts for each agent**:

**`domains/home_decor/prompts/query_analyzer.yaml`**:

- Analysis template with home decor examples
- Entity extraction examples
- Intent classification examples

**`domains/home_decor/prompts/query_generator.yaml`**:

- Query expansion templates
- Synonym hints for home decor terms
- Intent-specific expansion strategies

**`domains/home_decor/prompts/task_orchestrator.yaml`**:

- Workflow planning examples
- Tool selection criteria
- Multi-step workflow patterns

**`domains/home_decor/prompts/retrieval_planner.yaml`**:

- Strategy selection examples
- Filter building examples
- Reranking decision criteria

**`domains/home_decor/prompts/context_assembler.yaml`**:

- Curation examples
- Source diversity guidelines
- Token budget management examples

**`domains/home_decor/prompts/generator.yaml`**:

- Generation templates (advice style vs product style)
- Citation integration examples
- Domain-specific tone guidelines

**`domains/home_decor/prompts/evaluator.yaml`**:

- Grading criteria
- Hallucination detection examples
- Improvement note templates

**`domains/home_decor/prompts/refiner.yaml`**:

- Refinement strategies
- Citation addition examples
- Coverage improvement patterns

---

#### **6.3 Retrieval Configuration** (Days 4-5)

**File**: `domains/home_decor/retrieval/config.yaml`

**Contents**:

```yaml
indexes:
  blog_chunks:
    type: hybrid
    fields:
      - name: content
        type: text
      - name: title
        type: text
        boost: 2.0
      - name: heading_path
        type: text
        boost: 1.5
    metadata_filters:
      - room_types
      - styles
      - materials
      - colors
      - budget_indicators

  products:
    type: dense
    fields:
      - name: title
        type: text
      - name: description
        type: text
      - name: detailed_description
        type: text
    facets:
      - price_band
      - main_category
      - sub_category
      - brand
      - material_category
      - color_family

tools:
  blog_retriever:
    index: blog_chunks
    default_k: 20
    rerank: llm_judge
    best_for: ["ADVICE", "MIXED"]

  product_search:
    index: products
    default_k: 15
    rerank: none # Products have structured data
    best_for: ["PRODUCT_RECOMMENDATION", "MIXED"]

capabilities:
  methods:
    bm25:
      description: "Keyword-based matching"
      best_for: "Product names, exact features"

    dense:
      description: "Semantic similarity"
      best_for: "Conceptual design queries"

    hybrid:
      description: "BM25 + Dense fusion"
      best_for: "Complex mixed queries"

  reranking:
    llm_judge:
      mode: listwise # Default
      judge_top_k: 30
      cost_per_query: "medium"

  diversification:
    mmr:
      lambda_default: 0.7
      lambda_range: [0.5, 0.9]
```

**Deliverables (Phase 6)**:

- ✅ Complete home decor schema
- ✅ All agent prompts configured
- ✅ Retrieval policies defined
- ✅ Integration tests with real queries

---

### **Phase 7: Testing & Validation** (Week 10)

**Goal**: Comprehensive testing and domain portability validation

---

#### **7.1 Unit Tests** (Days 1-2)

**Test Coverage**:

- Each agent in isolation
- LLM client mocking
- Config loader validation
- Retrieval engine correctness
- RRF fusion accuracy

---

#### **7.2 Integration Tests** (Days 2-3)

**Test Scenarios**:

**Simple Query (Fast Path)**:

```
Input: "blue sofas"
Expected:
  - Intent: PRODUCT_RECOMMENDATION
  - Complexity: ~0.2
  - Path: fast
  - Retrieval: Hybrid (k=20, no rerank)
  - Output: Product recommendations with citations
```

**Complex Query (Quality Path)**:

```
Input: "I'm renovating my small living room with modern style, need design tips and furniture recommendations under $2000"
Expected:
  - Intent: MIXED
  - Complexity: ~0.8
  - Path: quality
  - Retrieval: Hybrid (k=100) + LLM-judge rerank
  - Query expansion: 5-6 variants
  - Diversification: MMR
  - Output: Design advice + product recommendations
```

**Multi-turn Conversation**:

```
Turn 1: "I need bedroom ideas"
Turn 2: "Something modern"
Turn 3: "Show me furniture options"
Expected: Context preserved, entities accumulated
```

**OOD Query**:

```
Input: "How to cook pasta?"
Expected:
  - Intent: OOD
  - Response: Polite re-scoping to home decor
```

---

#### **7.3 Domain Independence Validation** (Days 4-5)

**Create Minimal Second Domain** (e.g., "Tech Support"):

**`domains/tech_support/schema.yaml`**:

```yaml
domain_name: tech_support
entity_examples:
  devices: ["laptop", "phone", "router"]
  issues: ["slow performance", "won't boot", "connectivity"]
intent_examples:
  - TROUBLESHOOTING
  - PRODUCT_RECOMMENDATION
```

**Test**: Run same core code with tech_support domain config

- Verify zero code changes needed
- Test query analysis with tech queries
- Validate domain isolation

**Goal**: Prove architecture is truly domain-agnostic

---

#### **7.4 Performance & Cost Benchmarks** (Day 5)

**Metrics**:

- Latency per agent (p50, p95, p99)
- Total pipeline latency (fast path vs quality path)
- Token usage per query
- Cost per query (LLM API costs)
- Quality scores (grounding, coverage)

**Targets**:

```
Fast Path:
  - Latency: < 3 seconds
  - Cost: < $0.05 per query
  - Quality: Grounding ≥ 0.75

Quality Path:
  - Latency: < 8 seconds
  - Cost: < $0.15 per query
  - Quality: Grounding ≥ 0.85
```

**Deliverables (Phase 7)**:

- ✅ Comprehensive test suite
- ✅ Domain independence proof
- ✅ Performance benchmarks
- ✅ Cost analysis

---

### **Phase 8: Production Readiness** (Week 11-12)

**Goal**: Observability, caching, API, deployment

---

#### **8.1 Observability Dashboard** (Week 11, Days 1-3)

**Features**:

- Agent execution traces (visualize pipeline flow)
- Quality metrics dashboard (scores, acceptance rates)
- Cost tracking (token usage, LLM costs)
- Performance monitoring (latency, throughput)
- Error tracking (failures, retries)

**Metrics to Track**:

```yaml
per_agent:
  - execution_count
  - avg_latency_ms
  - token_usage
  - error_rate

quality:
  - avg_grounding_score
  - avg_coverage_score
  - accept_rate (evaluator decisions)
  - refinement_improvement_delta

retrieval:
  - zero_result_rate
  - avg_chunks_retrieved
  - avg_chunks_used
  - rerank_effectiveness
```

---

#### **8.2 Caching Layer** (Week 11, Days 4-5)

**Purpose**: Reduce latency and costs

**Cache Types**:

**Query Result Cache**:

- Key: `hash(query + filters + strategy)`
- Value: Retrieved chunks
- TTL: 1 hour
- Hit rate target: 30-40%

**LLM Response Cache**:

- Key: `hash(prompt + model + temperature)`
- Value: LLM output
- TTL: 24 hours
- Hit rate target: 20-30%

**Embedding Cache**:

- Key: `hash(text + model)`
- Value: Embedding vector
- TTL: 7 days

**Implementation**: Redis or in-memory cache

---

#### **8.3 REST API** (Week 12, Days 1-3)

**Endpoints**:

**POST /query**

```json
Request:
{
  "query": "modern bedroom ideas",
  "domain": "home_decor",
  "conversation_id": "uuid",
  "history": [...],
  "options": {
    "force_quality_path": false
  }
}

Response:
{
  "answer": "...",
  "citations": [...],
  "diagnostics": {...}
}
```

**POST /feedback**

```json
{
  "query_id": "uuid",
  "thumbs_up": true,
  "comment": "Very helpful!"
}
```

**GET /health**

```json
{
  "status": "healthy",
  "domain": "home_decor",
  "agents_loaded": 9
}
```

---

#### **8.4 Documentation** (Week 12, Days 4-5)

**Create**:

- **API Documentation**: OpenAPI spec
- **Domain Creation Guide**: How to add new domains
- **Configuration Guide**: All config options explained
- **Deployment Guide**: Docker, K8s, cloud deployment
- **Troubleshooting Guide**: Common issues and fixes

**Deliverables (Phase 8)**:

- ✅ Observability dashboard
- ✅ Caching layer
- ✅ REST API
- ✅ Complete documentation

---

## Technology Stack

### Core Dependencies

```yaml
Language: Python 3.11+

LLM Interaction:
  - openai (GPT-4 API)
  - anthropic (Claude, optional)
  - instructor (structured outputs)

Retrieval:
  - qdrant-client (vector store)
  - sentence-transformers (embeddings)
  - rank-bm25 (BM25 implementation)

Config & Validation:
  - pyyaml (YAML parsing)
  - pydantic (schema validation)
  - jinja2 (template rendering)

Observability:
  - structlog (logging)
  - prometheus-client (metrics)
  - opentelemetry (tracing)

Caching:
  - redis (distributed cache)

API:
  - fastapi (REST API)
  - uvicorn (ASGI server)

Testing:
  - pytest
  - pytest-asyncio
  - pytest-mock
```

---

## Configuration Contract

### Every Domain Must Provide

**1. Schema Definition** (`schema.yaml`)

```yaml
domain_name: string
description: string
entity_examples: object # Hints for LLM, not exhaustive
intent_examples: array # Example intents with descriptions
complexity_indicators: object (optional)
```

**2. Agent Prompts** (`prompts/*.yaml`)

```
prompts/
├── query_analyzer.yaml
├── query_generator.yaml
├── task_orchestrator.yaml
├── retrieval_planner.yaml
├── context_assembler.yaml
├── generator.yaml
├── evaluator.yaml
└── refiner.yaml
```

Each prompt file must have:

```yaml
{agent_name}_template: |
  Jinja2 template with {{ variables }}

examples: array of input/output examples

model_config: (optional)
  temperature: number
  max_tokens: integer
```

**3. Retrieval Config** (`retrieval/config.yaml`)

```yaml
indexes: object # Index definitions
tools: object # Tool registry
capabilities: object # Available retrieval methods
```

**4. Data Artifacts** (`data/artifacts/`)

```
artifacts/
├── curated_chunks.json  # Preprocessed documents
├── embeddings/          # Precomputed vectors
└── metadata.json        # Corpus statistics
```

---

## Quality Assurance

### Code Quality Standards

- **Type Hints**: All functions type-annotated
- **Docstrings**: Google-style docstrings for all classes/functions
- **Linting**: Black (formatting), Ruff (linting), MyPy (type checking)
- **Test Coverage**: Minimum 80% coverage
- **No Magic Values**: All constants in config files

### Domain Agnostic Validation

**Red Flags** (must be zero):

- Hardcoded entity lists in code
- Hardcoded intent categories in code
- Hardcoded domain terms ("bedroom", "furniture", etc.)
- if/else branches for domain logic
- Domain-specific constants in core code

**Green Lights** (must exist):

- All domain logic in config files
- LLM makes all domain decisions
- Config-driven agent behavior
- Tests pass with multiple domains

---

## Risk Mitigation

### Technical Risks

**Risk**: LLM hallucinations in critical decisions
**Mitigation**:

- Evaluator agent catches hallucinations
- Grounding score threshold (0.8)
- Fallback to strict rules if confidence low

**Risk**: High latency (multiple LLM calls)
**Mitigation**:

- Fast path for simple queries
- Caching layer (30-40% hit rate)
- Parallel agent execution where possible

**Risk**: High costs (GPT-4 expensive)
**Mitigation**:

- Query result caching
- LLM response caching
- Use GPT-3.5-turbo for non-critical agents (configurable)
- Cost monitoring and budget alerts

**Risk**: Domain configs incomplete
**Mitigation**:

- Schema validation on startup
- Config testing framework
- Example domain configs as templates
- Detailed domain creation guide

---

## Success Metrics

### Phase Completion Criteria

**Phase 1-5** (Core Implementation):

- ✅ All agents implemented
- ✅ Unit tests pass (80%+ coverage)
- ✅ Integration tests pass
- ✅ Zero hardcoded domain logic

**Phase 6** (Home Decor Config):

- ✅ Complete schema with examples
- ✅ All agent prompts configured
- ✅ Real query tests pass
- ✅ Quality targets met (grounding ≥ 0.75)

**Phase 7** (Validation):

- ✅ Second domain (tech support) works with zero code changes
- ✅ Performance benchmarks met
- ✅ Cost per query < targets

**Phase 8** (Production):

- ✅ Observability dashboard live
- ✅ API deployed
- ✅ Documentation complete
- ✅ Ready for user testing

---

## Next Steps After Implementation

### Phase 9: User Testing & Iteration

- Beta testing with home decor queries
- Collect user feedback
- Refine prompts based on failure modes
- Tune thresholds (complexity, acceptance)

### Phase 10: Domain Expansion

- Add 2-3 new domains (legal, medical, e-commerce)
- Validate portability at scale
- Build domain creation toolkit

### Phase 11: Advanced Features

- Multi-modal support (images, videos)
- Conversational memory (long-term context)
- User preference learning
- A/B testing framework

---

## Appendix A: Key Design Decisions

### Why LLM-Driven Over Rule-Based?

**Traditional Approach** (rule-based):

```python
if "bedroom" in query and "ideas" in query:
    intent = "ADVICE"
elif price_mentioned:
    intent = "PRODUCT"
```

❌ Domain-specific  
❌ Brittle (fails on paraphrases)  
❌ Requires code changes per domain

**Our Approach** (LLM-driven):

```python
# Config provides examples only
result = llm.generate_structured(prompt_with_examples, schema)
intent = result['intent']  # LLM decides
```

✅ Domain-agnostic  
✅ Handles paraphrases naturally  
✅ Only config changes per domain

### Why Hybrid Search Over Pure Vector?

**Pure Vector Search**:

- ❌ Misses exact keyword matches
- ❌ Semantic drift issues
- ❌ Poor performance on product names/SKUs

**Hybrid (BM25 + Dense + RRF)**:

- ✅ Combines keyword precision + semantic recall
- ✅ 15-30% lift over pure vector (industry benchmarks)
- ✅ Configurable per query type

### Why LLM-Judge Reranking Over Cross-Encoder?

**Cross-Encoder** (trained model):

- ❌ Requires domain-specific training
- ❌ New ML microservice (violates GPT-4-only policy)
- ❌ Hard to adapt to new domains

**LLM-Judge** (GPT-4 reranking):

- ✅ Zero training needed
- ✅ GPT-4-centric architecture
- ✅ Domain-agnostic
- ✅ Explainable (provides reasoning)

---

## Appendix B: Example Query Flows

### Example 1: Simple Product Query (Fast Path)

**Input**: "blue sofas"

**Flow**:

1. **Query Analyzer**: Intent=PRODUCT, Entities=[{color: blue}, {product: sofa}], Complexity=0.2
2. **Path Decision**: Fast path (complexity < 0.45)
3. **Query Generator**: ["blue sofas", "blue couches"]
4. **Retrieval Planner**: Hybrid(k=20), filters=[color:blue, category:sofa], no rerank
5. **Information Retriever**: 18 results
6. **Context Assembler**: 5 products selected
7. **Generator**: "Here are blue sofas: [1] Modern Navy Sofa $599 [2]..."
8. **Evaluator**: Grounding=0.82, Coverage=0.90 → ACCEPT
9. **Output**: Product list with citations

**Latency**: ~2.5s | **Cost**: ~$0.03

---

### Example 2: Complex Mixed Query (Quality Path)

**Input**: "I'm renovating my teenage bedroom with modern style, need design tips and furniture recommendations under $800"

**Flow**:

1. **Query Analyzer**:
   - Intent=MIXED
   - Entities=[{room: bedroom, attributes: [teenage]}, {style: modern}, {budget: 800, operator: max}]
   - Complexity=0.82
2. **Path Decision**: Quality path
3. **Query Generator**:
   - ["teenage bedroom modern design ideas", "bedroom design for teens modern style", "bedroom ideas", "modern bedroom furniture under $800", "teen bedroom makeover modern"]
4. **Task Orchestrator**:
   - Step 1: blog_retriever (design tips) - parallel
   - Step 2: product_search (furniture) - parallel
5. **Retrieval Planner**: Hybrid(k=100), query_expansion=true, rerank=llm_judge(k=20), MMR(λ=0.7)
6. **Information Retriever**: 87 results → 20 after rerank → 10 after MMR
7. **Context Assembler**: 6 blog chunks + 4 products, 3 unique sources
8. **Generator**: "For a modern teenage bedroom, consider... [1] Color palettes... [2] Furniture options under $800: [3] Modern desk $299..."
9. **Evaluator**: Grounding=0.78, Coverage=0.72 → REFINE
10. **Refiner**: Added citation for color claim, expanded small space tips
11. **Evaluator (pass 2)**: Grounding=0.88, Coverage=0.85 → ACCEPT
12. **Output**: Design advice + product recommendations

**Latency**: ~7.2s | **Cost**: ~$0.12

---

## Appendix C: Prompt Engineering Guidelines

### Best Practices for Domain Configs

**1. Provide Diverse Examples** (not just happy path):

```yaml
examples:
  - query: "modern bedroom ideas" # Simple
  - query: "I need help with my living room" # Vague
  - query: "Show me sofas under $500 in blue" # Specific
  - query: "teenage bedroom makeover on a budget" # Multi-constraint
```

**2. Use Descriptive Reasoning**:

```yaml
examples:
  - query: "blue sofas"
    analysis:
      intent: "PRODUCT_RECOMMENDATION"
      reasoning: "Direct product request with color constraint"
```

**3. Show Edge Cases**:

```yaml
examples:
  - query: "How to cook pasta?" # OOD
    analysis:
      intent: "OOD"
      reasoning: "Food preparation, not home decor"
```

**4. Keep Templates General**:

```yaml
# ❌ Bad (domain-specific)
template: "Extract bedroom types and furniture categories"

# ✅ Good (domain-agnostic)
template: "Extract entities relevant to {{ domain_name }}"
```

---

## Conclusion

This implementation plan provides a comprehensive roadmap for building a **domain-agnostic, LLM-driven agentic RAG system**. By following this plan:

1. **Zero Hardcoding**: All domain logic lives in config files
2. **Reusable**: Same code works for any domain (home decor, legal, medical, etc.)
3. **GPT-4 Centric**: All reasoning performed by LLM
4. **Production-Ready**: Observability, caching, API, documentation

**Timeline**: 12 weeks from foundation to production deployment

**Next Action**: Begin Phase 0 (Foundation) with LLM client and config loader implementation.

---

**Document Status**: LOCKED ✅  
**Ready for Implementation**: YES  
**Architecture Validated**: YES (aligned with cited agentic RAG best practices)
