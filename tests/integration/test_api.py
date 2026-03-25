"""Integration tests for the FastAPI HTTP layer.

'Integration' here means: test the full HTTP request/response cycle
(routing, validation, serialization, error handling) against the real FastAPI
app, but with external services (agent, DB, Pinecone) still mocked.

This is distinct from unit tests because we're testing component INTERACTION:
  HTTP client → FastAPI router → Pydantic validation → endpoint function → response

What we're testing:
- GET /health returns 200 with the expected JSON shape
- POST /ask with a valid question returns 200 and the agent's answer
- POST /ask with a missing field returns 422 (Pydantic validation)
- POST /ask propagates a 500 when the agent raises an exception

The `client` fixture comes from conftest.py (TestClient wrapping the real app).
The `fake_answer` fixture is the string the mock agent is configured to return.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

import med_agentic_rag.agents.router as router_module
from langchain_core.messages import AIMessage


# ── GET /health ───────────────────────────────────────────────────────────────


def test_health_returns_200(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200


def test_health_returns_status_healthy(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["status"] == "healthy"


def test_health_returns_version(client: TestClient) -> None:
    data = client.get("/health").json()
    assert "version" in data


# ── POST /ask — happy path ────────────────────────────────────────────────────


def test_ask_returns_200_with_valid_question(
    client: TestClient, fake_answer: str
) -> None:
    response = client.post("/ask", json={"question": "How many patients?"})
    assert response.status_code == 200


def test_ask_response_contains_agent_answer(
    client: TestClient, fake_answer: str
) -> None:
    """The response body must include the exact string the agent returned."""
    data = client.post("/ask", json={"question": "How many patients?"}).json()
    assert data["agent_response"] == fake_answer


def test_ask_response_status_is_success(client: TestClient) -> None:
    data = client.post("/ask", json={"question": "test"}).json()
    assert data["status"] == "success"


# ── POST /ask — validation errors ────────────────────────────────────────────


def test_ask_missing_question_field_returns_422(client: TestClient) -> None:
    """Pydantic rejects a body that is missing the required 'question' field."""
    response = client.post("/ask", json={})
    assert response.status_code == 422


def test_ask_wrong_content_type_returns_422(client: TestClient) -> None:
    """A plain-text body instead of JSON is rejected."""
    response = client.post(
        "/ask",
        content="just a string",
        headers={"Content-Type": "text/plain"},
    )
    assert response.status_code == 422


# ── POST /ask — error handling ────────────────────────────────────────────────


def test_ask_returns_500_when_agent_raises(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the agent raises an exception the endpoint must return 500, not crash."""
    broken_executor = MagicMock()
    broken_executor.invoke.side_effect = RuntimeError("Pinecone timeout")
    monkeypatch.setattr(router_module, "agent_executor", broken_executor)

    response = client.post("/ask", json={"question": "anything"})

    assert response.status_code == 500


def test_ask_500_response_has_detail_field(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 500 body must include a 'detail' key — standard FastAPI error shape."""
    broken_executor = MagicMock()
    broken_executor.invoke.side_effect = ValueError("DB disconnected")
    monkeypatch.setattr(router_module, "agent_executor", broken_executor)

    data = client.post("/ask", json={"question": "anything"}).json()

    assert "detail" in data
