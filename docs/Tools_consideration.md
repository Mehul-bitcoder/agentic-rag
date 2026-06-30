## Based on the **Implementation Plan** document, here's the complete tech stack for building the agentic RAG system:

## **Core Technology Stack**

### **1. Programming Language**

- **Python 3.11+** - Main language for all components

---

### **2. LLM Interaction**

- **openai** - GPT-4 API integration (primary LLM provider)
- **anthropic** - Claude API (optional alternative provider)
- **instructor** - Structured output enforcement from LLMs (JSON mode)

---

### **3. Retrieval & Search**

- **qdrant-client** - Vector database (OSS, hybrid search support, metadata filtering)
- **sentence-transformers** - Generate embeddings for dense retrieval
- **rank-bm25** - BM25 keyword-based retrieval implementation
  **Why Qdrant?**
- Open-source
- Native hybrid search (BM25 + Dense)
- Excellent metadata filtering
- Scalable vector operations

---

### **4. Configuration & Validation**

- **pyyaml** - Parse YAML config files (schema, prompts, retrieval policies)
- **pydantic** - Schema validation and type safety for configs
- **jinja2** - Template rendering for domain-agnostic prompts

---

### **5. Observability & Monitoring**

- **structlog** - Structured logging with context
- **prometheus-client** - Metrics collection (agent performance, quality scores)
- **opentelemetry** - Distributed tracing (trace agent execution flow)

---

### **6. Caching**

- **redis** - Distributed cache for:
  - Query results
  - LLM responses
  - Embeddings

---

### **7. API Layer**

- **fastapi** - REST API framework (async, auto-docs, validation)
- **uvicorn** - ASGI server for FastAPI

---

### **8. Testing**

- **pytest** - Test framework
- **pytest-asyncio** - Async test support
- **pytest-mock** - Mocking LLM calls and external dependencies

---

### **9. Code Quality**

- **black** - Code formatting
- **ruff** - Fast Python linting
- **mypy** - Static type checking

---

## **Data Processing Tools**

### **Already Used (from your existing scripts)**

- **pandas** - Data manipulation (product cleaning, blog analysis)
- **openpyxl** - Excel file processing (product data)
- **markdown** - Parse markdown blog files

---

## **Development & Deployment**

### **Environment Management**

- **venv** or **poetry** - Python virtual environment
- **.env files** - Environment-specific configs (API keys, etc.)

### **Deployment (Phase 8)**

- **Docker** - Containerization
- **docker-compose** - Local multi-container orchestration
- **Kubernetes** (optional) - Production orchestration
- **Cloud Options**: AWS/GCP/Azure for hosting

---

## **Optional/Future Tools**

### **Database (if scaling beyond JSON)**

- **PostgreSQL** - Document store for production
- **MongoDB** - Alternative NoSQL document store

### **Message Queue (if async workflows needed)**

- **Celery** + **RabQ** - Background task processing

### **Model Serving (embeddings)**

- **sentence-transformers** (local) or **OpenAI embeddings API** (cloud)

---

## **Key Dependencies Summary**

```txt
# requirements.txt
# LLM
openai>=1.0.0
anthropic>=0.8.0
instructor>=0.5.0
# Retrieval
qdrant-client>=1.7.0
sentence-transformers>=2.2.0
rank-bm25>=0.2.2
# Config
pyyaml>=6.0
pydantic>=2.5.0
jinja2>=3.1.0
# Observability
structlog>=23.0.0
prometheus-client>=0.19.0
opentelemetry-api>=1.20.0
opentelemetry-sdk>=1.20.0
# Caching
redis>=5.0.0
# API
fastapi>=0.109.0
uvicorn[standard]>=0.26.0
# Testing
pytest>=7.4.0
pytest-asyncio>=0.21.0
pytest-mock>=3.12.0
# Code Quality
black>=23.12.0
ruff>=0.1.9
mypy>=1.8.0
# Data Processing (already in use)
pandas>=2.1.0
openpyxl>=3.1.0
markdown>=3.5.0
# Utilities
python-dotenv>=1.0.0
tenacity>=8.2.0  # Retry logic
```

---

## **Infrastructure Choices**

| Component           | Tool                  | Why                                    |
| ------------------- | --------------------- | -------------------------------------- |
| **Vector DB**       | Qdrant                | OSS, hybrid search, metadata filtering |
| **LLM Provider**    | OpenAI (GPT-4)        | Best reasoning, structured outputs     |
| **Embedding Model** | sentence-transformers | Local control, cost-effective          |
| **Cache**           | Redis                 | Fast, distributed, proven              |
| **API Framework**   | FastAPI               | Modern, async, auto-docs               |
| **Config Format**   | YAML                  | Human-readable, hierarchical           |
| **Prompt Engine**   | Jinja2                | Flexible templating                    |

---

## **No Custom ML Models**

:white_tick: **GPT-4 for all reasoning** (as per GPT-4-centric policy)
:white_tick: **No cross-encoders** (replaced by LLM-judge)
:white_tick: **No fine-tuning** (prompt engineering only)
:white_tick: **No custom classifiers** (LLM handles all classification)

---

## **Cost Considerations**

**Estimated Monthly Costs (10K queries/month)**:

- **OpenAI API (GPT-4)**: ~$150-300 (depends on caching hit rate)
- **Qdrant Cloud** (optional): $0 (OSS self-hosted) or ~$50-100 (managed)
- **Redis Cache**: $10-20 (managed service) or $0 (self-hosted)
- **Server Hosting**: $50-200 (depends on cloud provider/scale)
  **Total**: ~$210-620/month for 10K queries

---

## **Next Steps**

1. **Set up Python 3.11+ environment**
2. **Install core dependencies** (`requirements.txt`)
3. **Configure OpenAI API key**
4. **Set up Qdrant** (Docker container or cloud)
5. **Begin Phase 0**: LLM client + config loader
