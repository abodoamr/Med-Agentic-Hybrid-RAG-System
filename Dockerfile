# ──────────────────────────────────────────────────────────────────────────────
# Multi-stage Docker build for the FastAPI backend
#
# Why multi-stage?
#   Stage 1 ("builder") installs all build tools and compiles dependencies.
#   Stage 2 ("runtime") copies only the installed packages + app code.
#   Result: ~150 MB image instead of ~800 MB.  Smaller image = smaller
#   attack surface + faster pulls in CI and deployment.
#
# Build:  docker build -t med-agentic-rag .
# Run:    docker run -p 8000:8000 --env-file .env med-agentic-rag
# ──────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system deps needed to compile psycopg2-binary, numpy, etc.
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Copy only dependency metadata first → Docker layer caching.
# Dependencies change rarely; code changes often. This means `pip install`
# is cached and re-run only when pyproject.toml changes.
COPY pyproject.toml ./

# Install production dependencies into a clean prefix we can copy later.
# --no-cache-dir avoids storing the pip download cache inside the image.
RUN pip install --no-cache-dir --prefix=/install .

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# libpq is needed at runtime for psycopg2
RUN apt-get update && \
    apt-get install -y --no-install-recommends libpq5 curl && \
    rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application code
COPY med_agentic_rag/ ./med_agentic_rag/

# ── Security: non-root user ──────────────────────────────────────────────────
# Why? If the container is compromised, the attacker only has `appuser`
# privileges — they cannot install packages, modify system files, or
# escalate to root. Required by most container security policies.
RUN groupadd --system appuser && \
    useradd --system --gid appuser --no-create-home appuser
USER appuser

# ── Health check ─────────────────────────────────────────────────────────────
# Docker and orchestrators (Compose, K8s) use this to determine if the
# container is ready to receive traffic. If /health fails 3 times in a row,
# the container is marked unhealthy and can be restarted automatically.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

# Use exec form (JSON array) so uvicorn receives SIGTERM directly.
# Shell form (string) wraps the process in /bin/sh, which swallows signals
# → the container takes 10s to stop instead of shutting down gracefully.
CMD ["uvicorn", "med_agentic_rag.app:app", "--host", "0.0.0.0", "--port", "8000"]
