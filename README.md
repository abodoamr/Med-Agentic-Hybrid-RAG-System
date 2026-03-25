# Med-Agentic RAG: Enterprise Hybrid Intelligence for Epilepsy Care

[![CI](https://github.com/abodoamr/Med-Agentic-Hybrid-RAG-System/actions/workflows/ci.yml/badge.svg)](https://github.com/abodoamr/Med-Agentic-Hybrid-RAG-System/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph_ReAct-orange)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A **production-grade Hybrid RAG system** that combines **structured patient data** (PostgreSQL) with **unstructured EEG research** (Pinecone vector search), orchestrated by a **LangGraph ReAct agent** that autonomously decides which data source to query.

Built as a graduation project for EEG seizure prediction at Petra University, then refactored to demonstrate senior-level software engineering practices.

---

## Architecture

```mermaid
graph TB
    User([User]) --> Frontend[Streamlit Frontend]
    Frontend -->|POST /ask| API[FastAPI Backend]
    API --> Agent[LangGraph ReAct Agent]
    Agent -->|Structured queries| SQL[PostgreSQL<br/>Patients, Appointments,<br/>Billing, Doctors]
    Agent -->|Research queries| Vector[Pinecone Vector DB<br/>EEG Research Papers<br/>157+ indexed chunks]
    Agent -->|Complex queries| Both{Both Sources}
    Both --> SQL
    Both --> Vector
    Agent -->|reasoning| LLM[GPT-4o-mini<br/>via OpenRouter]
    API -->|observability| LangSmith[LangSmith Tracing]

    style Agent fill:#f59e0b,stroke:#d97706,color:#000
    style SQL fill:#3b82f6,stroke:#2563eb,color:#fff
    style Vector fill:#10b981,stroke:#059669,color:#fff
    style LLM fill:#8b5cf6,stroke:#7c3aed,color:#fff
```

**How it works:** The agent receives a question and reasons about which tool(s) to call. Patient data questions go to SQL, research questions go to Pinecone vector search, and complex questions trigger both. The agent synthesizes results into a final answer.

---

## Key Features

| Feature | What it does | Why it matters |
|---|---|---|
| **Hybrid Retrieval** | ReAct agent autonomously routes to SQL, vector search, or both | No hardcoded routing rules — the LLM decides based on the question |
| **Typed Configuration** | pydantic-settings with validation at startup | Missing API keys crash immediately, not silently at runtime |
| **Structured Logging** | JSON-formatted logs replacing all print statements | Parseable by log aggregators (ELK, CloudWatch) |
| **98% Test Coverage** | 29 unit + integration tests with mocked external services | Patches intercept module-level side effects before any import |
| **CI/CD Pipeline** | 4-job GitHub Actions: lint, test, Docker build, security scan | Every PR is automatically validated |
| **Multi-stage Docker** | 150MB production image with health checks | 5x smaller than naive build, non-root user, signal handling |
| **RAG Evaluation** | 26 QA pairs, LLM-as-judge metrics, cost tracking | Answer relevancy, faithfulness, tool routing accuracy |
| **Architecture Docs** | ADRs, Mermaid diagrams, contribution guidelines | Documented *why* behind every major technical decision |

---

## Tech Stack

| Layer | Technology | Why this choice |
|---|---|---|
| Agent Framework | LangGraph (ReAct) | Stateful reasoning loop with autonomous tool selection |
| LLM | GPT-4o-mini via OpenRouter | Cost-effective, OpenRouter enables provider switching |
| Vector DB | Pinecone | Managed, scales without ops, metadata filtering |
| Relational DB | PostgreSQL | Production standard, rich SQL toolkit support |
| Embeddings | text-embedding-3-small | Best cost/quality ratio for medical text |
| Backend | FastAPI | Async, auto-generated OpenAPI docs, type validation |
| Frontend | Streamlit | Rapid prototyping with professional UI components |
| Config | pydantic-settings | Typed env vars, .env loading, validation at startup |
| Testing | pytest + 98% coverage | Mocked external services, session-level patching |
| CI/CD | GitHub Actions | Lint + test + build + security on every push |
| Containerization | Docker + Compose | Multi-stage build, health-gated startup |
| Observability | LangSmith | Token usage, latency, tool call tracing |

---

## Quick Start

### Option A: Docker Compose (recommended)

```bash
git clone https://github.com/abodoamr/Med-Agentic-Hybrid-RAG-System.git
cd Med-Agentic-Hybrid-RAG-System

# Configure secrets
cp .env.example .env
# Edit .env with your OPENAI_API_KEY, PINECONE_API_KEY, and POSTGRES_PASSWORD

docker-compose up -d
# API:      http://localhost:8000
# Frontend: http://localhost:8501
# Swagger:  http://localhost:8000/docs
```

### Option B: Local Development

```bash
# Prerequisites: Python 3.11+, PostgreSQL running locally

git clone https://github.com/abodoamr/Med-Agentic-Hybrid-RAG-System.git
cd Med-Agentic-Hybrid-RAG-System

# Install dependencies
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Edit .env with your keys and DATABASE_URL

# Run
uvicorn med_agentic_rag.app:app --reload          # API on :8000
streamlit run frontend/app.py                       # Frontend on :8501
```

---

## Testing

```bash
# Run all tests with coverage
pytest

# Expected output:
# 29 passed, 0 failed
# Coverage: 98%
# Time: < 1 second (all external services are mocked)
```

**Testing strategy:** External services (Pinecone, PostgreSQL, OpenAI, LangGraph) are patched at the session level in `conftest.py` *before* any project module is imported. This intercepts module-level side effects in `tools.py` that connect to databases at import time.

---

## RAG Evaluation

```bash
# Run the full evaluation suite (requires live API keys)
python eval/run_eval.py

# Run a specific category
python eval/run_eval.py --category structured

# Dry run (no LLM calls)
python eval/run_eval.py --dry-run
```

**4 metrics** across **26 gold-standard QA pairs:**

| Metric | Type | What it measures |
|---|---|---|
| Answer Relevancy | LLM-as-judge | Does the answer address the question? |
| Faithfulness | LLM-as-judge | Is the answer grounded in retrieved context? |
| Tool Routing | Deterministic | Did the agent pick the correct tool? |
| Context Precision | LLM-as-judge | Are retrieved documents relevant? |

---

## Project Structure

```
Med-Agentic-Hybrid-RAG-System/
├── .github/
│   ├── workflows/              # CI, release, eval pipelines
│   ├── dependabot.yml          # Automated dependency updates
│   └── pull_request_template.md
├── med_agentic_rag/            # Main application package
│   ├── app.py                  # FastAPI entry point + endpoints
│   ├── config.py               # pydantic-settings configuration
│   ├── logging_config.py       # Structured logging setup
│   ├── agents/
│   │   ├── router.py           # LangGraph ReAct agent setup
│   │   └── tools.py            # SQL toolkit + Pinecone retriever
│   └── database/
│       ├── setup.py            # PostgreSQL schema + CSV loading
│       └── vector_store.py     # PDF chunking + Pinecone indexing
├── tests/
│   ├── conftest.py             # Session-level patches for external services
│   ├── unit/                   # Config, tools, router tests
│   └── integration/            # HTTP endpoint tests
├── eval/
│   ├── datasets/               # 26 gold-standard QA pairs
│   ├── metrics.py              # LLM-as-judge + deterministic metrics
│   ├── run_eval.py             # Evaluation runner with CLI
│   └── cost_tracker.py         # Token usage + cost tracking
├── frontend/
│   ├── app.py                  # Streamlit UI
│   └── Dockerfile
├── docs/
│   └── architecture.md         # ADRs, diagrams, scalability plan
├── deploy/
│   └── railway.toml            # Railway cloud config
├── Dockerfile                  # Multi-stage production build
├── docker-compose.yml          # Full stack orchestration
├── pyproject.toml              # Dependencies + tool config (PEP 621)
├── CONTRIBUTING.md
├── CHANGELOG.md
└── LICENSE
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — returns status and version |
| `POST` | `/ask` | Route a clinical question to the hybrid RAG agent |

**Example:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many patients are registered?"}'
```

---

## Architecture Decisions

Key decisions are documented as ADRs in [docs/architecture.md](docs/architecture.md):

- **LangGraph over plain LangChain** — stateful ReAct loop with autonomous tool selection
- **Pinecone over Chroma/FAISS** — managed infrastructure, no self-hosted vector DB ops
- **OpenRouter as LLM proxy** — switch providers without code changes
- **pydantic-settings over os.getenv** — typed, validated, fail-fast configuration
- **Multi-stage Docker** — 150MB image vs 800MB naive build

---

## License

MIT License. See [LICENSE](LICENSE) for details.

Built by **Abdulrahman** | Petra University
