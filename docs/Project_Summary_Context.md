# Agentic RAG Project - Complete Context Summary

## Project Overview

Building a smart conversational agent for home decor that provides design advice and product recommendations, grounded in blog content and product catalog data. The system uses agentic RAG architecture with LLM-controlled orchestration for intelligent routing, clarification, and self-correction.

## Key Architecture Decisions - LOCKED

### **Agentic RAG Architecture (LOCKED)**

- **8 Specialized Agents**: Each with clear, single responsibility
- **Sequential Pipeline**: Query Analyzer → Task Orchestrator → Retrieval Planner → Information Retriever → Context Assembler → LLM/Generator → Response Evaluator → Response Refiner
- **Feedback Loops**: Learning and adaptation through evaluation and refinement
- **Agent Interface**: Central orchestrator managing the entire agentic loop

### **LLM-Centric Control**

- Use GPT-4 class models for all critical decision-making across all agents
- Avoid small classifiers; prefer LLM reasoning capabilities for conversational contexts
- Each agent is a GPT-4–driven program (prompt + config), not a separate ML service
- No new ML microservices or custom training will be introduced; constraints are data-level only
- Configure model parameters per agent (temperature, max tokens) via feature flags
- Feedback-driven improvements are implemented as telemetry-based policy/threshold updates (no RL/fine-tuning).

### Cross-References

- See `docs/LLM_First_Principles.md` for zero-hardcoding, policy-in-config, sparse-data “always show something” precedence, and missing-product alternatives.
- See `docs/Conversational_State_and_Referential_Resolution.md` for session context, slot lifecycle rules, referential resolution, and selection behavior.

### **Data-First Approach**

- Prioritized comprehensive data assessment before any code implementation
- Cleaned and normalized both product and blog data before building retrieval systems
- Established minimal viable schemas based on data quality analysis

## Data Assessment & Processing

### **Product Data Analysis**

- **Source**: `backend/data/products/BH_PD.xlsx` (Excel with multiple sheets)
- **Analysis**: Identified consistent vs inconsistent columns, missing data patterns
- **Key Findings**:
  - Core reliable fields: product_id, sku, title, description, main_category, sub_category, brand, mrp_raw, product_url, image_url
  - Critical gaps: size, room, pricing inconsistency
  - Required normalization: price parsing, category standardization, material/color mapping

### **Blog Data Analysis**

- **Source**: `backend/data/blogs/` (1,136 markdown files)
- **Analysis**: Content quality, duplication, relevance, metadata richness
- **Key Findings**:
  - Average quality score: ~72
  - 742 high-quality files, 394 medium-quality
  - 0 duplicate groups detected
  - Rich domain metadata extractable (room types, styles, materials, colors, budget indicators)

### **Data Processing Pipeline**

- **Product Cleaning**: Price normalization, category standardization, material/color mapping, room inference, size extraction
- **Blog Curation**: Quality-based filtering, heading-based chunking, metadata extraction, citation generation
- **Outputs**: Cleaned product data, curated blog chunks with anchors and citations

## Repository Structure

```
backend/
├── scripts/           # Analysis and processing scripts
│   ├── analyze_products.py
│   ├── analyze_blogs.py
│   ├── clean_products.py
│   └── curate_and_chunk_blogs.py
├── tests/            # Test cases (ready for implementation)
├── reports/          # Analysis reports and documentation
│   ├── blog_analysis_report.json
│   ├── product_analysis_report.json
│   └── PRODUCT_DATA_ANALYSIS_REPORT.md
├── data/
│   ├── blogs/        # Source markdown files (1,136 files)
│   ├── products/     # Source Excel + cleaned data
│   │   ├── BH_PD.xlsx
│   │   └── cleaned_products_cleaned.json
│   └── artifacts/    # Processed artifacts
│       ├── curated_blogs.json
│       ├── blog_chunks.json
│       └── curation_report.json
└── .venv/           # Python virtual environment
```

## Technical Specifications

### **Product Schema (Minimal Viable)**

- **Core Fields**: product_id, sku, title, description, detailed_description, main_category, sub_category, brand, mrp_raw, product_url, image_url
- **Optional Fields**: primary_material, pattern, colour, end_use, manufacture_details, country_of_origin, discount_percentage
- **Derived Fields**: price (parsed), price_band, material_category, color_family, inferred_room, inferred_size, reliability_flags

### **Blog Chunking Strategy**

- **Method**: Heading-based segmentation with 10-30% overlap
- **Metadata**: Title, heading_path, anchor, domain metadata (room_types, styles, materials, colors, budget_indicators)
- **Citations**: Format "Title › Heading" with anchor links
- **Quality Bands**: High (≥70), Medium (40-69), Low (<40)

### **Retrieval Architecture**

- **Hybrid Search**: BM25 + Dense embeddings + RRF (Reciprocal Rank Fusion)
- **Re-ranking**: LLM-judge (GPT-4) pairwise/listwise reranking; optional heuristic tie-breakers (fit/diversity); no trained weights
- **Diversification**: MMR (Maximal Marginal Relevance) + deduplication
- **Multi-Query**: Intent-specific query expansion and rewriting

## Agentic RAG Components - LOCKED ARCHITECTURE

### **8 Specialized Agents (LOCKED)**

1. **Agent Interface**: Main orchestrator, coordinates all agents, manages feedback loops
2. **Query Analyzer**: Intent classification, query decomposition, entity extraction, complexity assessment
3. **Task Orchestrator**: Workflow planning, tool selection, multi-step task coordination
4. **Retrieval Planner**: Dynamic strategy selection (BM25/Dense/Hybrid), optimization parameters
5. **Information Retriever**: Executes retrieval using specialized tools (Blog Retriever, Product Search, Facet Suggestor, Guardrails)
6. **Context Assembler**: Intelligent chunk merging, context formatting, citation management
7. **LLM/Generator**: Domain-specific response generation with citations
8. **Response Evaluator**: Quality assessment, relevance checking, confidence scoring
9. **Response Refiner**: Iterative improvement, feedback integration, learning signals

### **Intent Classification (Query Analyzer)**

- `ADVICE`: Design guidance, styling tips, how-to questions
- `PRODUCT_RECOMMENDATION`: Specific product search and recommendations
- `MIXED`: Combination of advice and product needs
- `OOD`: Out-of-domain queries requiring re-scoping

### **Tools (Information Retriever)**

- **Blog Retriever**: Vector search with citation generation
- **Product Search**: Faceted search with filtering and ranking
- **Facet Suggestor**: Dynamic clarification questions (budget, style, room, color)
- **Guardrails**: Safety and content filtering

### **Feedback Loops (LOCKED)**

- **Evaluation → Task Orchestrator**: Quality feedback influences future task planning
- **Refinement → Agent Interface**: Learning signals for system improvement
- **Complexity → Agent Interface**: Route simple queries through fast path

## Engineering Standards

### **Cursor Rules** (`docs/Cursor_Rules.md`)

- Scalable and reusable approaches
- No hard-fixation to test cases
- LLM-controlled orchestration
- Configuration-driven decisions
- Data-first principles
- Comprehensive observability

### **Code Quality**

- High verbosity, readable code
- Meaningful names and early returns
- No silent exception swallowing
- Domain constants in configs
- Cross-platform path handling

## Current Status

### **Completed**

- ✅ Data assessment and quality analysis
- ✅ Product data cleaning and normalization
- ✅ Blog curation and chunking
- ✅ Repository structure and organization
- ✅ Documentation and specifications
- ✅ Engineering guidelines and standards

### **Ready for Implementation**

- 🔄 Vector indexing and embedding generation
- 🔄 LLM-based intent router
- 🔄 Tool implementation (blog retriever, product search)
- 🔄 Dialog policy and clarification system
- 🔄 Self-grading and refinement loops
- 🔄 API and conversational interface

## Key Files & Artifacts

### **Data Artifacts**

- `backend/data/products/cleaned_products_cleaned.json` - Normalized product data
- `backend/data/artifacts/curated_blogs.json` - High/medium quality blogs
- `backend/data/artifacts/blog_chunks.json` - Retrieval-ready chunks
- `backend/data/artifacts/curation_report.json` - Processing statistics

### **Documentation**

- `docs/Agentic_RAG_Components_Map.md` - Complete architecture blueprint
- `docs/Cursor_Rules.md` - Engineering guidelines
- `docs/Product_Schema_Spec_and_Data_Cleaning.md` - Product data specifications
- `docs/Blog_Curation_and_Chunking_Spec.md` - Blog processing specifications

### **Scripts**

- `backend/scripts/analyze_products.py` - Product data analysis
- `backend/scripts/analyze_blogs.py` - Blog quality assessment
- `backend/scripts/clean_products.py` - Product data cleaning
- `backend/scripts/curate_and_chunk_blogs.py` - Blog curation and chunking

## Next Steps Priority - LOCKED ROADMAP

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

## Technical Context

- **Environment**: Python virtual environment in `backend/.venv`
- **Data Sources**: 1,136 markdown blogs + Excel product catalog
- **Processing**: Pandas, regex, JSON for data handling
- **Architecture**: Agentic RAG with LLM-controlled orchestration
- **Domain**: Home decor with focus on design advice and product recommendations

---

## ARCHITECTURE LOCKED ✅

**This agentic RAG architecture is now LOCKED and will not change during implementation.**

**Key Principles:**

- 8 specialized agents with clear responsibilities
- Sequential pipeline with feedback loops
- Learning and adaptation capabilities
- Domain-specific optimization for home decor

### LLM Policy - LOCKED (GPT-4 Centric)

- All reasoning, planning, analysis, evaluation, and refinement are performed by GPT-4 class models.
- No additional ML microservices or custom models will be added.
- We apply constraints at the data layer (retrieval filters, schema validation, guardrails) while preserving GPT-4’s full contextual and reasoning capabilities.
- Each agent is implemented as a GPT-4 prompt/program with configuration only.

**Next Step:** Begin Phase 1 implementation with Agent Interface and Query Analyzer.

This summary provides complete context for continuing development of the agentic RAG system for home decor applications.
