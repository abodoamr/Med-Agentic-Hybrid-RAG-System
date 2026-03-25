"""FastAPI application entry point.

Run with:
    uvicorn med_agentic_rag.app:app --reload
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from med_agentic_rag.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Handle startup and graceful shutdown.

    Why lifespan instead of @app.on_event?
    - on_event is deprecated in FastAPI >= 0.93.
    - lifespan lets you run teardown code (after yield) even on SIGTERM,
      so in-flight requests can finish before the process exits.
    """
    logger.info("Starting Med-Agentic RAG API...")
    # Import here so connection errors surface with a clear log message
    from med_agentic_rag.agents.router import agent_executor  # noqa: F401

    logger.info("Agent initialized. API is ready.")
    yield
    logger.info("Shutting down Med-Agentic RAG API.")


app = FastAPI(
    title="Hospital Hybrid RAG API",
    description=(
        "Hybrid RAG agent combining structured SQL patient data "
        "with unstructured EEG research via Pinecone vector search."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# ── Request / Response models ──────────────────────────────────────────────────


class QueryRequest(BaseModel):
    """Incoming question payload."""

    question: str

    model_config = {"json_schema_extra": {"example": {"question": "How many patients are registered?"}}}


class QueryResponse(BaseModel):
    """Successful agent response."""

    status: str
    agent_response: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "success",
                "agent_response": "There are 50 patients registered in the hospital database.",
            }
        }
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health", tags=["ops"])
async def health_check() -> dict[str, str]:
    """Liveness probe — used by Docker HEALTHCHECK and load balancers."""
    return {"status": "healthy", "version": app.version}


@app.post("/ask", response_model=QueryResponse, tags=["agent"])
async def ask_agent(request: QueryRequest) -> QueryResponse:
    """Route a clinical question to the hybrid RAG agent.

    The agent decides automatically whether to query:
    - PostgreSQL (structured patient/appointment data)
    - Pinecone (unstructured EEG research documents)
    - Both (for complex multi-part questions)
    """
    from med_agentic_rag.agents.router import agent_executor

    logger.info("Received question (first 80 chars): %.80s", request.question)

    try:
        response = agent_executor.invoke(
            {"messages": [HumanMessage(content=request.question)]}
        )
        final_answer: str = response["messages"][-1].content
        logger.info("Agent produced answer (%d chars)", len(final_answer))
        return QueryResponse(status="success", agent_response=final_answer)

    except Exception:
        logger.exception("Unhandled error in /ask endpoint")
        raise HTTPException(
            status_code=500,
            detail="Internal server error while processing the request.",
        )
