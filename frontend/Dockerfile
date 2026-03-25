# ──────────────────────────────────────────────────────────────────────────────
# Streamlit frontend container
#
# Simpler than the backend (no compiled C extensions), so a single-stage
# build is fine. Streamlit's dependency footprint is large (~400 MB) but
# there's no multi-stage trick that meaningfully shrinks it.
#
# Build:  docker build -t med-rag-frontend frontend/
# Run:    docker run -p 8501:8501 -e API_URL=http://api:8000/ask med-rag-frontend
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install only what the frontend needs
RUN pip install --no-cache-dir streamlit requests

COPY app.py .

# Non-root user (same pattern as backend)
RUN groupadd --system appuser && \
    useradd --system --gid appuser --no-create-home appuser
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

EXPOSE 8501

# --server.address=0.0.0.0 makes Streamlit listen on all interfaces
# (default is localhost, which is unreachable from outside the container).
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
