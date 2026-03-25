# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.6.0] - 2026-03-25

### Added
- Full README rewrite with Mermaid architecture diagram, badges, and quick start
- `docs/architecture.md` with system context, component diagram, ADRs, and scalability plan
- `CONTRIBUTING.md` with dev setup, branch naming, and PR checklist
- `CHANGELOG.md` (this file)
- MIT LICENSE
- Response model examples in FastAPI endpoints for better auto-generated docs

## [0.5.0] - 2026-03-25

### Added
- `eval/datasets/eval_questions.json` — 26 gold-standard QA pairs across 4 categories
- `eval/metrics.py` — 4 RAG quality metrics (answer relevancy, faithfulness, tool routing, context precision)
- `eval/run_eval.py` — evaluation runner with CLI, summary tables, and JSON output
- `eval/cost_tracker.py` — LangChain callback handler for token usage and cost tracking
- `.github/workflows/eval.yml` — automated evaluation on agent code changes

## [0.4.0] - 2026-03-25

### Added
- `Dockerfile` — multi-stage build (~150MB), non-root user, HEALTHCHECK
- `frontend/Dockerfile` — Streamlit container
- `.dockerignore` — excludes secrets, tests, data from build context
- `deploy/railway.toml` — Railway cloud deployment config

### Changed
- `docker-compose.yml` — full stack (API + Frontend + DB) with health-gated startup, no hardcoded passwords
- `frontend/app.py` — API_URL now configurable via environment variable
- `.env.example` — added POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB variables

## [0.3.0] - 2026-03-25

### Added
- `.github/workflows/ci.yml` — 4-job pipeline: lint, test, build, security (Trivy)
- `.github/workflows/release.yml` — tag-triggered build + push to GHCR
- `.github/dependabot.yml` — weekly dependency updates for pip and GitHub Actions
- `.github/pull_request_template.md` — PR description template with checklist

## [0.2.0] - 2026-03-25

### Added
- `tests/conftest.py` — session-level patches for external services
- `tests/unit/test_config.py` — Settings validation (8 tests)
- `tests/unit/test_tools.py` — tool function behavior (6 tests)
- `tests/unit/test_router.py` — agent orchestration (4 tests)
- `tests/integration/test_api.py` — HTTP endpoint tests (9 tests)
- 70% minimum coverage enforced in pyproject.toml

## [0.1.0] - 2026-03-25

### Added
- `pyproject.toml` — replaces requirements.txt (PEP 621 standard)
- `med_agentic_rag/` package structure (replaces `src/`)
- `med_agentic_rag/config.py` — pydantic-settings for typed, validated configuration
- `med_agentic_rag/logging_config.py` — structured logging (replaces all print statements)
- `.pre-commit-config.yaml` — black, ruff, mypy, trailing-whitespace hooks
- `/health` endpoint for liveness probes
- Proper `.gitignore` covering Python, IDE, testing, and Docker artifacts

### Changed
- All `os.getenv()` calls replaced with `settings.*` imports
- All `print()` calls replaced with `logger.info()` / `logger.exception()`
- Hardcoded database URL in `tools.py` replaced with `settings.database_url`
- English docstrings and type hints added throughout

### Removed
- `requirements.txt` (replaced by pyproject.toml)
- `src/` directory (replaced by `med_agentic_rag/` package)

## [0.0.1] - 2026-03-24

### Added
- Initial commit: FastAPI backend, Streamlit frontend, LangGraph agent
- PostgreSQL + Pinecone hybrid retrieval
- CSV data loading and PDF vector indexing
