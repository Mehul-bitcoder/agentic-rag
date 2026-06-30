# Agentic RAG System - Complete Technical Specification

## Executive Summary

We have developed a **domain-agnostic, LLM-driven agentic RAG system** that uses GPT-4 for all reasoning, planning, analysis, evaluation, and refinement decisions. The system is designed to be portable across any domain (home decor, legal, medical, e-commerce) by changing only configuration files—**zero code changes required**.

### Core Architecture Principles

1. **100% LLM-Driven**: All reasoning performed by GPT-4 class models
2. **Zero Hardcoding**: No domain-specific logic in code
3. **Config-Driven**: Domain behavior defined in YAML/JSON configs
4. **Telemetry-Based Learning**: Continuous improvement via policy updates (no RL/fine-tuning)
5. **"Always Show Something"**: Helpful responses even under data sparsity

---

## System Architecture

### Agentic Pipeline Overview

**Full Agentic Pipeline (Quality Path):**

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

**2-Shot Hot Path (Fast Path):**

```
User Query
    ↓
Shot 1: Query Analysis (GPT-3.5-turbo) → Intent|Route|Confidence|Query|Slots
    ↓
Deterministic Context Assembly → Retrieved chunks + citations
    ↓
Shot 2: Response Generation (GPT-4) → Final answer with citations
```

### 8 Specialized Agents (LOCKED Architecture)

1. **Agent Interface (Orchestrator)**: Main coordinator managing entire pipeline
2. **Query Analyzer**: Intent classification, entity extraction, complexity assessment
3. **Smart Query Generator**: Multi-aspect query expansion and variants
4. **Task Orchestrator**: Workflow planning and tool selection
5. **Retrieval Planner**: Strategy selection (BM25/Dense/Hybrid), parameters
6. **Information Retriever**: Execute retrieval using specialized tools
7. **Context Assembler**: Intelligent chunk curation and citation management
8. **LLM Generator**: Domain-specific response generation with citations
9. **Response Evaluator**: Quality assessment and accept/refine decisions
10. **Response Refiner**: Iterative improvement based on feedback

---

## Technical Implementation Details

### Technology Stack

**Core Dependencies:**

- **Language**: Python 3.11+
- **LLM**: OpenAI GPT-4/4o-mini, GPT-3.5-turbo (2-shot optimization)
- **Vector Store**: Qdrant (OSS, hybrid search, metadata filtering)
- **Embeddings**: sentence-transformers
- **BM25**: rank-bm25
- **API**: FastAPI + uvicorn
- **Caching**: Redis
- **Observability**: structlog, Prometheus, OpenTelemetry
- **Config**: Pydantic, PyYAML, Jinja2
- **Testing**: pytest

### 2-Shot Implementation Details

**Shot 1: Ultra-Fast Query Analysis**

```python
# GPT-3.5-turbo for speed
fast_llm = LLMClient(model="gpt-3.5-turbo", timeout=10)
response = fast_llm.chat(messages, temperature=0.0, max_tokens=32)

# Parse structured format: INTENT|ROUTE|CONFIDENCE|QUERY|SLOTS
parts = response.split("|")
intent = parts[0].strip()
route = parts[1].strip()  # "blogs" or "products"
confidence = float(parts[2].strip())
query = parts[3].strip()
slots = parse_slots(parts[4])  # room=bedroom,style=modern
```

**Deterministic Context Assembly**

```python
# No LLM calls - pure algorithmic assembly
def deterministic_assemble(retrieved_chunks, token_budget=4000, max_items=6):
    # Sort by relevance score
    # Deduplicate by source_id and product_key
    # Select top items within token budget
    # Separate blogs and products
    return {"context": assembled_text, "blogs": [...], "products": [...]}
```

**Shot 2: High-Quality Generation**

```python
# GPT-4 for quality
generation_messages = [
    Message(role="system", content=generation_prompt),
    Message(role="user", content=f"Context: {context}\nQuery: {query}")
]
answer = gpt4_client.chat(messages, temperature=0.7, max_tokens=512)
```

### Retrieval Architecture

**Hybrid Search Strategy:**

- **BM25**: Keyword-based retrieval with field boosting
- **Dense**: Semantic similarity using embeddings
- **RRF Fusion**: Reciprocal Rank Fusion combining both methods
- **LLM-Judge Reranking**: GPT-4 pairwise/listwise reranking
- **MMR Diversification**: Maximal Marginal Relevance for diversity

**RRF Fusion Formula:**

```
RRF_score(doc) = Σ (1 / (k + rank_i))
where k=60 (constant), rank_i is position in each result list
```

### Quality Gates & Thresholds

**Acceptance Criteria:**

- **Grounding Score**: ≥ 0.8 (how well answer is supported by context)
- **Coverage Score**: ≥ 0.75 (how completely query is answered)
- **Source Diversity**: Minimum 3 unique sources
- **Complexity Cutoffs**: 0.45/0.75 (fast vs quality path routing)

### 2-Shot Hot Path Architecture

The system implements a **2-shot approach** (also called "2-call hot path") for optimal performance:

**Shot 1: Query Analysis & Intent Classification**

- **Purpose**: Ultra-fast query understanding and routing
- **Model**: GPT-3.5-turbo (faster, cheaper)
- **Output**: Intent, route, confidence, slots, rewritten query
- **Format**: `INTENT|ROUTE|CONFIDENCE|QUERY|SLOTS`
- **Timeout**: 10 seconds
- **Target**: < 500ms

**Shot 2: Contextual Response Generation**

- **Purpose**: Generate grounded answer with retrieved context
- **Model**: GPT-4 (higher quality)
- **Input**: Retrieved chunks + assembled context
- **Output**: Final answer with citations
- **Target**: < 2 seconds

### Fast Path vs Quality Path

**Fast Path** (complexity < 0.45):

- **2-shot approach**: Query analysis → Retrieval → Generation
- Single query (no expansion)
- Hybrid search (k=20, no rerank)
- Skip diversification
- Single-pass generation
- Skip refinement
- **Target**: < 3 seconds, < $0.05 per query

**Quality Path** (complexity ≥ 0.45):

- **Full agentic pipeline**: All 8 agents
- Multi-query expansion
- Hybrid search (k=100) + LLM-judge rerank
- MMR diversification
- Multi-pass generation
- Evaluator + Refiner loop
- **Target**: < 8 seconds, < $0.15 per query

---

## Data Processing Pipeline

### Product Data Schema

**Core Fields:**

- `product_id`, `sku`, `title`, `description`, `detailed_description`
- `main_category`, `sub_category`, `brand`, `mrp_raw`
- `product_url`, `image_url`

**Derived Fields:**

- `price` (parsed), `price_band`, `material_category`
- `color_family`, `inferred_room`, `inferred_size`
- `reliability_flags`

### Blog Processing Strategy

**Chunking Method:**

- Heading-based segmentation with 10-30% overlap
- Quality bands: High (≥70), Medium (40-69), Low (<40)
- Metadata extraction: room_types, styles, materials, colors, budget_indicators
- Citation format: "Title › Heading" with anchor links

**Data Sources:**

- **Blogs**: 1,136 markdown files → curated chunks
- **Products**: Excel catalog → cleaned JSON
- **Quality**: Average score ~72, 742 high-quality files

---

## Domain Configuration System

### Domain-Agnostic Architecture

**What Changes Per Domain:**

- ✅ Agent prompts (YAML files)
- ✅ Entity examples (schema hints)
- ✅ Intent examples (classification hints)
- ✅ Retrieval capabilities config
- ✅ Data artifacts

**What Never Changes:**

- ❌ Agent orchestration code
- ❌ LLM extraction logic
- ❌ Strategy selection logic
- ❌ Filter construction logic
- ❌ Storage interfaces

### Configuration Contract

**Every Domain Must Provide:**

1. **Schema Definition** (`schema.yaml`):

```yaml
domain_name: string
description: string
entity_examples: object # Hints for LLM, not exhaustive
intent_examples: array # Example intents with descriptions
complexity_indicators: object (optional)
```

2. **Agent Prompts** (`prompts/*.yaml`):

```yaml
{agent_name}_template: |
  Jinja2 template with {{ variables }}

examples: array of input/output examples

model_config: (optional)
  temperature: number
  max_tokens: integer
```

3. **Retrieval Config** (`retrieval/config.yaml`):

```yaml
indexes: object # Index definitions
tools: object # Tool registry
capabilities: object # Available retrieval methods
```

---

## Conversational State Management

### Session State Model

**Core Components:**

- **Session Identity**: Unique session ID and turn index
- **Slots**: Generic facets (product_type, style, color, budget, etc.)
- **Filters**: Metadata filters derived from slots
- **Last Result Set**: Stable ordered list of product identifiers
- **Selected Product**: Currently referenced product ID
- **Context Stack**: Breadcrumb of prior top-level slots

### Referential Resolution

**Ordinal Resolution:**

- "first", "second", "third" → indices in latest result list
- Stable ordering maintained across turns

**Pronoun Resolution:**

- "that one", "it" → most recent explicit mention
- Fallback to top result when unambiguous

**State Lifecycle Rules:**

- **Top-level slot change** (confidence ≥ 0.8): Clear dependent slots
- **Slot merging**: Accept updates when confidence ≥ 0.75
- **Result set stability**: Keep selected product if still present

---

## API Specification

### Endpoints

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
  "diagnostics": {
    "intent": "ADVICE",
    "complexity_score": 0.3,
    "path_taken": "fast",
    "retrieval_strategy": "Hybrid",
    "chunks_retrieved": 18,
    "chunks_used": 5,
    "evaluation_scores": {
      "grounding": 0.82,
      "coverage": 0.90
    }
  }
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

## Observability & Monitoring

### Metrics Tracked

**Per-Agent Metrics:**

- Execution count, average latency, token usage, error rate

**Quality Metrics:**

- Average grounding score, coverage score, accept rate
- Refinement improvement delta

**Retrieval Metrics:**

- Zero result rate, average chunks retrieved/used
- Rerank effectiveness

**Cost Metrics:**

- Token usage per query, LLM API costs
- Cache hit rates

### Telemetry Collection

**Structured Logging:**

- Agent execution traces (step-by-step)
- State deltas and confidences
- Decision thresholds used
- Error tracking and retries

**Export Formats:**

- JSON logs for analysis
- Prometheus metrics for dashboards
- OpenTelemetry traces for debugging

---

## Performance Characteristics

### Benchmarks

**2-Shot Hot Path (Fast Path):**

- **Shot 1**: < 500ms (GPT-3.5-turbo analysis)
- **Shot 2**: < 2 seconds (GPT-4 generation)
- **Total Latency**: < 3 seconds
- **Cost**: < $0.05 per query
- **Quality**: Grounding ≥ 0.75

**Full Agentic Pipeline (Quality Path):**

- **Latency**: < 8 seconds
- **Cost**: < $0.15 per query
- **Quality**: Grounding ≥ 0.85

### Caching Strategy

**Query Result Cache:**

- Key: `hash(query + filters + strategy)`
- TTL: 1 hour
- Hit rate target: 30-40%

**LLM Response Cache:**

- Key: `hash(prompt + model + temperature)`
- TTL: 24 hours
- Hit rate target: 20-30%

**Embedding Cache:**

- Key: `hash(text + model)`
- TTL: 7 days

---

## Implementation Status

### Completed Components ✅

1. **Foundation Infrastructure**:

   - LLM client abstraction with structured outputs
   - Prompt renderer with Jinja2 templates
   - Config loader with Pydantic validation
   - Observability framework (structlog, metrics, tracing)

2. **2-Shot Hot Path Implementation**:

   - **Shot 1**: GPT-3.5-turbo query analysis with structured parsing
   - **Deterministic Context Assembly**: Zero-LLM algorithmic assembly
   - **Shot 2**: GPT-4 response generation with citations
   - **Performance**: < 3 seconds total latency, < $0.05 per query

3. **All 8 Agents** (Full Agentic Pipeline):

   - Query Analyzer (intent, entities, complexity)
   - Smart Query Generator (multi-aspect expansions)
   - Task Orchestrator (workflow planning)
   - Retrieval Planner (strategy selection)
   - Information Retriever (execution)
   - Context Assembler (curation, citations)
   - LLM Generator (grounded answers)
   - Response Evaluator (quality assessment)
   - Response Refiner (iterative improvement)

4. **Agent Interface (Orchestrator)**:

   - End-to-end pipeline coordination
   - Fast/quality path routing with 2-shot optimization
   - Error handling and fallbacks
   - Telemetry aggregation

5. **Retrieval System**:

   - Qdrant vector store integration
   - BM25, Dense, Hybrid engines
   - LLM-judge reranking
   - MMR diversification

6. **Conversation State**:

   - Redis-based session storage
   - Deterministic state reducer
   - Referential resolution
   - Selection mapping

7. **API Layer**:

   - FastAPI endpoints
   - Chat controller with 2-call hot path
   - Session management
   - Health monitoring

8. **Home Decor Domain**:
   - Complete schema and prompts
   - Retrieval capabilities config
   - Data artifacts (blogs, products)

### Production Readiness Features ✅

1. **Observability**:

   - Structured logging with context
   - Performance metrics collection
   - Error tracking and recovery
   - Health check endpoints

2. **Caching**:

   - Redis-based caching layer
   - Query result fingerprinting
   - LLM response caching
   - Embedding cache

3. **Quality Assurance**:
   - Comprehensive test suite
   - Integration tests
   - Domain independence validation
   - Performance benchmarks

---

## Key Design Decisions

### Why 2-Shot Approach Over Single LLM Call?

**Single LLM Call Approach:**

- ❌ High latency (3-8 seconds per query)
- ❌ High cost (GPT-4 for all operations)
- ❌ Overkill for simple queries
- ❌ No optimization for different query complexities

**2-Shot Hot Path Approach:**

- ✅ **Speed**: GPT-3.5-turbo for fast analysis (< 500ms)
- ✅ **Cost**: Cheaper model for classification, expensive model only for generation
- ✅ **Quality**: GPT-4 for final answer generation
- ✅ **Scalability**: Handles high-volume simple queries efficiently
- ✅ **Fallback**: Automatically escalates to full agentic pipeline for complex queries

**Deterministic Context Assembly:**

- ✅ **Zero LLM calls** for context curation
- ✅ **Predictable performance** (no LLM variability)
- ✅ **Fast execution** (pure algorithmic)
- ✅ **Consistent quality** (deterministic deduplication)

### Why Hybrid Search Over Pure Vector?

**Pure Vector Search:**

- ❌ Misses exact keyword matches
- ❌ Semantic drift issues
- ❌ Poor performance on product names/SKUs

**Hybrid (BM25 + Dense + RRF):**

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

## Domain Portability Proof

### Home Decor Domain (Current)

- **Schema**: Room types, styles, materials, colors, budget bands
- **Intents**: ADVICE, PRODUCT_RECOMMENDATION, MIXED, OOD
- **Data**: 1,136 blogs + product catalog
- **Prompts**: 8 agent-specific prompt templates

### Second Domain Example (Tech Support)

```yaml
domain_name: tech_support
entity_examples:
  devices: ["laptop", "phone", "router"]
  issues: ["slow performance", "won't boot", "connectivity"]
intent_examples:
  - TROUBLESHOOTING
  - PRODUCT_RECOMMENDATION
```

**Validation**: Same core code works with tech_support domain config

- ✅ Zero code changes needed
- ✅ Query analysis works with tech queries
- ✅ Domain isolation maintained

---

## Future Roadmap

### Phase 9: User Testing & Iteration

- Beta testing with real queries
- User feedback collection
- Prompt refinement based on failure modes
- Threshold tuning (complexity, acceptance)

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

## Conclusion

This Agentic RAG system represents a **complete implementation** of a domain-agnostic, LLM-driven architecture that:

1. **Eliminates Hardcoding**: All domain logic lives in config files
2. **Ensures Portability**: Same code works for any domain
3. **Maintains GPT-4 Centricity**: All reasoning performed by LLM
4. **Provides Production Readiness**: Observability, caching, API, documentation
5. **Delivers Quality**: Grounding ≥ 0.8, coverage ≥ 0.75, source diversity ≥ 3

The system is **ready for production deployment** and can be extended to new domains through configuration changes only, proving its true domain-agnostic nature.

---

**Document Status**: COMPLETE ✅  
**Implementation Status**: PRODUCTION READY ✅  
**Architecture Validated**: YES (aligned with agentic RAG best practices)
