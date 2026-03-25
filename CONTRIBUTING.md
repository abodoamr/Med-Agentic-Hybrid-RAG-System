# Contributing

## Development Setup

```bash
# Clone the repository
git clone https://github.com/abodoamr/Med-Agentic-Hybrid-RAG-System.git
cd Med-Agentic-Hybrid-RAG-System

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

# Install with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Start PostgreSQL
docker compose up db -d

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

## Branch Naming

```
feature/short-description    # New functionality
fix/short-description        # Bug fixes
refactor/short-description   # Code improvements (no behavior change)
docs/short-description       # Documentation only
ci/short-description         # CI/CD changes
eval/short-description       # Evaluation dataset or metrics changes
```

## Commit Convention

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add cost tracking to eval pipeline
fix: handle empty query in /ask endpoint
refactor: extract database connection into factory
test: add unit tests for tool routing
docs: update architecture diagram with eval flow
ci: add Trivy security scanning to CI
```

## Running Checks

```bash
# Format code
black .

# Lint
ruff check .
ruff check --fix .    # auto-fix where possible

# Type check
mypy med_agentic_rag/

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/unit/test_tools.py

# Run tests matching a pattern
pytest -k "test_health"
```

## Running Evaluation

```bash
# Full evaluation (requires API keys in .env)
python -m eval.run_eval

# Single category
python -m eval.run_eval --category structured

# Validate dataset without API calls
python -m eval.run_eval --dry-run
```

## Pull Request Checklist

Before submitting a PR:

- [ ] `ruff check .` passes
- [ ] `black --check .` passes
- [ ] `pytest` passes with >= 70% coverage
- [ ] No secrets or credentials in the diff
- [ ] If agent behavior changed: run eval and note any score changes
