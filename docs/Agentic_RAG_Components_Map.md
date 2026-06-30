# Agentic RAG Components Map - LOCKED ARCHITECTURE

## System Architecture Overview - Agentic Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           USER INTERFACE LAYER                                  │
├─────────────────────────────────────────────────────────────────────────────────┤
│  Chat UI / API Gateway  │  Conversation Manager  │  Response Formatter        │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        AGENT INTERFACE (Main Orchestrator)                      │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Manages entire agentic loop                                                  │
│  • Coordinates all sub-agents                                                   │
│  • Handles feedback loops and learning                                          │
│  • Routes between fast path and quality path                                    │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        QUERY ANALYZER (Agent 1)                                │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Intent classification (ADVICE/PRODUCT/MIXED/OOD)                            │
│  • Query decomposition & entity extraction                                     │
│  • Complexity assessment (Simple vs Complex)                                   │
│  • Multi-intent query handling                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        TASK ORCHESTRATOR (Agent 2)                             │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Task breakdown & planning                                                   │
│  • Tool selection & sequencing                                                 │
│  • Execution workflow management                                               │
│  • Multi-step task coordination                                                │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        RETRIEVAL PLANNER (Agent 3)                             │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Strategy selection (BM25/Dense/Hybrid)                                      │
│  • Re-ranking decision                                                         │
│  • Diversification strategy                                                    │
│  • Query-specific optimization                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      INFORMATION RETRIEVER (Agent 4)                           │
├─────────────────────────────────────────────────────────────────────────────────┤
│  Blog Retriever    │  Product Search    │  Facet Suggestor  │  Guardrails      │
│  • Vector Search   │  • Filtered Query  │  • Budget/Style   │  • Safety        │
│  • BM25 Hybrid     │  • Faceted Search  │  • Room/Color     │  • Content       │
│  • Re-ranking      │  • Price Range     │  • Material      │    Filtering     │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        CONTEXT ASSEMBLER (Agent 5)                             │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Merge retrieved chunks                                                      │
│  • Add query context & history                                                 │
│  • Format for LLM consumption                                                  │
│  • Citation management                                                         │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        LLM/GENERATOR (Agent 6)                                 │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Response generation with context                                            │
│  • Domain-specific prompting                                                   │
│  • Citation integration                                                        │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      RESPONSE EVALUATOR (Agent 7)                              │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Quality assessment                                                          │
│  • Relevance checking                                                          │
│  • Confidence scoring                                                          │
│  • Source verification                                                         │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      RESPONSE REFINER (Agent 8)                                │
├─────────────────────────────────────────────────────────────────────────────────┤
│  • Improvement based on evaluation                                             │
│  • Feedback loop to Agent Interface                                            │
│  • Iterative refinement                                                        │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            INDEXING & STORAGE LAYER                            │
├─────────────────────────────────────────────────────────────────────────────────┤
│  Vector Store        │  Document Store    │  Metadata Store  │  Cache Layer    │
│  • Embeddings        │  • Chunked Blogs   │  • Facets        │  • Query Cache  │
│  • Dense Vectors     │  • Product Records │  • Categories    │  • LLM Cache    │
│  • Similarity Search │  • Citations       │  • Attributes    │  • Results      │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              DATA PROCESSING LAYER                             │
├─────────────────────────────────────────────────────────────────────────────────┤
│  Data Ingestion      │  Content Processing │  Quality Control │  Schema Manager │
│  • Blog Parser       │  • Chunking         │  • Validation    │  • Normalization│
│  • Product Cleaner   │  • Metadata Extract │  • Deduplication│  • Type Safety  │
│  • Format Converter  │  • Citation Gen     │  • Quality Score │  • Versioning   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Component Details - LOCKED AGENTIC ARCHITECTURE

### 1. **Agent Interface (Main Orchestrator)**

- **Purpose**: Central coordination of all agents and feedback loops
- **Responsibilities**:
  - Route queries between fast path and quality path
  - Coordinate agent execution sequence
  - Manage feedback loops and learning
  - Handle error recovery and fallbacks
- **Inputs**: User query, conversation history, system state
- **Outputs**: Orchestration decisions, agent coordination signals

### 2. **Query Analyzer (Agent 1)**

- **Purpose**: Deep query understanding and decomposition
- **Responsibilities**:
  - Intent classification (ADVICE/PRODUCT/MIXED/OOD)
  - Query decomposition into subqueries
  - Entity extraction (rooms, styles, budgets, materials)
  - Complexity assessment (Simple vs Complex)
  - Multi-intent query handling
- **Inputs**: Raw user query, conversation context
- **Outputs**: Analyzed query with intent, entities, complexity score

### 3. **Task Orchestrator (Agent 2)**

- **Purpose**: Workflow planning and task coordination
- **Responsibilities**:
  - Break down complex tasks into subtasks
  - Plan execution sequence and dependencies
  - Select appropriate tools for each subtask
  - Manage multi-step workflows
  - Handle parallel vs sequential execution
- **Inputs**: Analyzed query from Query Analyzer
- **Outputs**: Task breakdown, execution plan, tool assignments

### 4. **Retrieval Planner (Agent 3)**

- **Purpose**: Dynamic retrieval strategy optimization
- **Responsibilities**:
  - Select retrieval method (BM25/Dense/Hybrid)
  - Determine re-ranking necessity
  - Choose diversification strategy
  - Optimize chunk size and overlap
  - Adapt strategy based on query type
- **Inputs**: Task breakdown, query characteristics
- **Outputs**: Retrieval strategy, parameters, optimization settings

### 5. **Information Retriever (Agent 4)**

- **Purpose**: Execute retrieval using specialized tools
- **Tools**:
  - **Blog Retriever**: Vector search with citation generation
  - **Product Search**: Faceted search with filtering
  - **Facet Suggestor**: Dynamic clarification questions
  - **Guardrails**: Safety and content filtering
- **Inputs**: Retrieval strategy, query, filters
- **Outputs**: Retrieved chunks, metadata, citations

### 6. **Context Assembler (Agent 5)**

- **Purpose**: Intelligent context preparation for LLM
- **Responsibilities**:
  - Merge retrieved chunks intelligently
  - Add query context and conversation history
  - Format context for optimal LLM consumption
  - Manage citation integration
  - Handle context length optimization
- **Inputs**: Retrieved chunks, query context, conversation history
- **Outputs**: Formatted context, citation mapping

### 7. **LLM/Generator (Agent 6)**

- **Purpose**: Response generation with domain expertise
- **Responsibilities**:
  - Generate responses using assembled context
  - Apply domain-specific prompting strategies
  - Integrate citations naturally
  - Maintain conversational flow
- **Inputs**: Formatted context, generation parameters
- **Outputs**: Generated response with citations

### 8. **Response Evaluator (Agent 7)**

- **Purpose**: Quality assessment and validation
- **Responsibilities**:
  - Assess response quality and relevance
  - Verify source accuracy and citations
  - Score confidence levels
  - Identify improvement areas
- **Inputs**: Generated response, original query, sources
- **Outputs**: Quality scores, improvement suggestions

### 9. **Response Refiner (Agent 8)**

- **Purpose**: Iterative improvement and refinement
- **Responsibilities**:
  - Implement improvements based on evaluation
  - Handle refinement loops
  - Provide feedback to Agent Interface
  - Manage iteration limits
- **Inputs**: Response, evaluation results, improvement suggestions
- **Outputs**: Refined response, feedback signals

## Data Flow - LOCKED AGENTIC PIPELINE

### **Query Processing Flow**

1. **User Input** → Agent Interface
2. **Query Analysis** → Query Analyzer (intent + decomposition + complexity)
3. **Task Planning** → Task Orchestrator (workflow + tool selection)
4. **Strategy Planning** → Retrieval Planner (method + parameters)
5. **Information Retrieval** → Information Retriever (tools execution)
6. **Context Assembly** → Context Assembler (chunk merging + formatting)
7. **Response Generation** → LLM/Generator (domain-specific generation)
8. **Quality Evaluation** → Response Evaluator (assessment + scoring)
9. **Response Refinement** → Response Refiner (improvement + feedback)
10. **Final Response** → Agent Interface → User

### **Feedback Loops**

- **Evaluation → Task Orchestrator**: Quality feedback influences future task planning
- **Refinement → Agent Interface**: Learning signals for system improvement
- **Complexity → Agent Interface**: Route simple queries through fast path

## Implementation Phases - LOCKED ROADMAP

### **Phase 1: Core Agent Infrastructure**

1. Agent Interface (main orchestrator)
2. Query Analyzer (intent + decomposition)
3. Basic Task Orchestrator (simple workflows)
4. Vector indexing and basic retrieval

### **Phase 2: Retrieval Intelligence**

1. Retrieval Planner (strategy selection)
2. Enhanced Information Retriever (all tools)
3. Context Assembler (intelligent merging)
4. Basic LLM/Generator

### **Phase 3: Quality & Learning**

1. Response Evaluator (quality assessment)
2. Response Refiner (improvement loops)
3. Feedback integration
4. Learning mechanisms

### **Phase 4: Optimization & Scaling**

1. Performance optimization
2. Caching strategies
3. Advanced monitoring
4. Production deployment

## Storage & Infrastructure - LOCKED

### **Indexing & Storage Layer**

- **Vector Store**: Embeddings, similarity search, scalable operations
- **Document Store**: Chunked blogs, product records, citations, version control
- **Metadata Store**: Product attributes, blog categories, quality scores
- **Cache Layer**: Query results, LLM responses, embeddings, session state

### **Data Processing Layer**

- **Data Ingestion**: Blog parser, product cleaner, format converters
- **Content Processing**: Chunking, metadata extraction, citation generation
- **Quality Control**: Validation, deduplication, error handling
- **Schema Manager**: Definitions, normalization, type safety

## Configuration & Monitoring - LOCKED

### **Feature Flags**

- Agent execution paths (fast vs quality)
- Retrieval method selection
- Re-ranking strategies
- Learning mechanisms
- GPT-4 model and parameters per agent

### **Scalability Features**

- Agent horizontal scaling
- Caching strategies
- Batch processing
- Load balancing

### **Monitoring & Observability**

- Agent performance metrics
- Quality scores per agent
- Learning progress tracking
- System health monitoring

---

## ARCHITECTURE LOCKED ✅

**This agentic RAG architecture is now LOCKED and will not change during implementation.**

**Key Principles:**

- 8 specialized agents with clear responsibilities
- Sequential pipeline with feedback loops
- Learning and adaptation capabilities
- Domain-specific optimization for home decor

### LLM-First Alignment (Cross-References)

- This architecture adheres to zero-hardcoding, schema-driven behavior, and LLM-planned retrieval as defined in `docs/LLM_First_Principles.md`.
- Conversational context and referential resolution (e.g., ordinals like "the second one") follow `docs/Conversational_State_and_Referential_Resolution.md`.
- Helpfulness under sparse data and the "always show something" precedence are LLM-planned strategies with acceptance gates and telemetry, per the principles document.

### LLM Policy - LOCKED (GPT-4 Centric)

- All reasoning, planning, analysis, evaluation, and refinement are performed by GPT-4 class models.
- No new ML microservices or custom model training will be introduced.
- Data constraints only: retrieval filters, schema validations, and guardrails constrain inputs/outputs; reasoning remains GPT-4-native.
- Each agent is implemented as a GPT-4 prompt/program with configuration, not as a separate ML service.
- Model knobs (temperature, max tokens, system prompts) are configurable per agent via feature flags.
- Feedback-driven improvements are implemented as telemetry-based policy/threshold updates (no RL/fine-tuning).

**Next Step:** Begin Phase 1 implementation with Agent Interface and Query Analyzer.

## Agent Specifications (LOCKED)

### 1) Agent Interface (Main Orchestrator)

- Purpose: Coordinate end-to-end flow, manage fast/quality paths, handle retries.
- Inputs: user_query, conversation_history, system_flags, prior_eval_signals.
- Outputs: final_response, citations, telemetry_summary.
- GPT-4 Prompt Contract:
  - System: "You are the orchestrator. Decide the minimal set of agent steps to answer safely and accurately. Prefer fast path for simple queries; otherwise use quality path."
  - Requires structured JSON plan: {"path":"fast|quality","steps":[...],"rationale":"..."}.
- Config Knobs: path_override, max_iterations, timeout_s, safety_level.
- Decision Logic: if complexity_score ≤ threshold and single-intent → fast; else quality.
- Failure Handling: degrade to fast path on planner timeout; emit fallback answer with apology+citations if retrieval fails.
- Observability: record selected_path, steps_executed, total_tokens, total_latency_ms.

### 2) Query Analyzer

- Purpose: Classify intent, extract entities, decompose queries, score complexity.
- Inputs: user_query, conversation_history.
- Outputs: {intent, entities, subqueries[], complexity_score (0..1), reasoning}.
- GPT-4 Prompt Contract:
  - System: "Extract structured semantics without answering."
  - JSON schema enforced; no free text outside fields.
- Entities: room_types, styles, materials, colors, budget, dimensions, constraints.
- Config: complexity_thresholds {fast_cutoff: 0.45, quality_cutoff: 0.75}, extraction_patterns (descriptive examples), max_subqueries.
- Failure Handling: if low confidence, request minimal clarification hints back to Orchestrator.
- Observability: intent_confidence, num_entities, num_subqueries.

### 3) Task Orchestrator

- Purpose: Turn analyzed query into executable plan (steps + tool bindings).
- Inputs: analyzed_query, feature_flags, system_capabilities.
- Outputs: task_plan {steps: [{tool, purpose, inputs, needs_context}], parallelizable: bool}.
- GPT-4 Prompt Contract: "Generate the smallest correct plan. Avoid unnecessary tools."
- Config: allow_parallel, max_steps, guardrails_policy.
- Failure Handling: if plan invalid, fall back to single-step retrieval→generation.
- Observability: steps_count, parallelizable, plan_confidence.

### 4) Retrieval Planner

- Purpose: Select retrieval strategy and parameters per subquery.
- Inputs: subquery, entities, corpus_stats.
- Outputs: retrieval_strategy {method: BM25|Dense|Hybrid, k, rerank: none|llm_judge, mmr_lambda, filters}.
- GPT-4 Prompt Contract: "Choose the most efficient strategy to maximize answerability; return only structured config."
- Config: default_k, mmr_lambda_range, dense_model_name (config value; not a new service), bm25_boosts, llm_judge_mode: pairwise|listwise, judge_top_k (e.g., 30).
- Failure Handling: if strategy conflicts with available indexes, fall back to Hybrid(k=20, rerank=llm_judge).
- Observability: method_chosen, k, rerank_used.

- Ranking/Relevance Tuning: Perform LLM-judge (GPT-4) pairwise/listwise reranking over the top `judge_top_k` candidates; optionally apply heuristic tie-breakers (fit/diversity); no trained weights.

### 5) Information Retriever

- Purpose: Execute retrieval via existing tools and indexes.
- Inputs: retrieval_strategy, subquery, filters.
- Outputs: retrieved_chunks[], citations[] (title, heading, anchor, url), diagnostics.
- GPT-4 Usage: None for execution; GPT-4 used only to summarize retrieval rationales when requested.
- Config: max_chunks_per_tool, tool_timeouts_ms.
- Failure Handling: on zero results, relax filters; on repeated zero, escalate to Orchestrator for replan.
- Observability: hits, latency_ms_per_tool, zero_hit_rate.

### 6) Context Assembler

- Purpose: Build optimal context window with deduplication and citation alignment.
- Inputs: retrieved_chunks[], analyzed_query, conversation_history, limits(max_tokens).
- Outputs: assembled_context, citations_map, token_usage.
- GPT-4 Prompt Contract: "Select and order chunks to maximize answerability; prefer diversity; preserve citation mapping; return curated list." (structured list with chunk_ids and reasons).
- Config: max_context_tokens, mmr_lambda, diversity_by_source, dedup_threshold, source_diversity_min: 3.
- Failure Handling: if context too long, auto-trim by lowest marginal utility.
- Observability: context_token_count, unique_sources, trimmed_chunks.

### 7) LLM/Generator

- Purpose: Generate the grounded answer using assembled context.
- Inputs: assembled_context, user_query, style_prefs, citation_map.
- Outputs: answer_text, inline_citations, reasoning_summary, safety_notes.
- GPT-4 Prompt Contract:
  - System: "Answer strictly grounded in provided context. If missing info, state limitations and ask for clarification."
  - Style: helpful, concise, domain-aware; include citations where claims are grounded.
- Config: temperature, top_p, max_tokens, style presets (advice vs product).
- Failure Handling: if grounding risk detected, switch to cautious mode and request clarifications.
- Observability: tokens_in/out, grounding_warnings, refusal_flags.

### 8) Response Evaluator

- Purpose: Self-grade answer quality and grounding.
- Inputs: answer_text, assembled_context, user_query, citations.
- Outputs: {grade_overall, grounding_score, coverage_score, action: accept|refine, notes[]}.
- GPT-4 Prompt Contract: "Be a strict grader. Do not rewrite; only grade and point out gaps."
- Config: acceptance_thresholds {grounding_min: 0.8, coverage_min: 0.75}, penalty_weights for hallucination and missing citations.
- Failure Handling: if conflicting signals, default to refine when stakes are high.
- Observability: scores, accept_rate, common_errors.

### 9) Response Refiner

- Purpose: Improve answer based on evaluator feedback.
- Inputs: answer_text, evaluator_notes, assembled_context, user_query.
- Outputs: refined_answer_text, updated_citations, improvements_log.
- GPT-4 Prompt Contract: "Revise only where justified by notes; preserve correct content; keep citations aligned."
- Config: max_refine_passes, rewrite_aggressiveness (low/medium/high).
- Failure Handling: if improvements degrade grounding, revert to previous answer and mark final.
- Observability: passes_used, delta_length_tokens, improvement_categories.
