"""Tests for med_agentic_rag.agents.router.

What we're testing:
- agent_executor is created (not None)
- ask_agent() calls agent_executor.invoke() with correct message structure
- ask_agent() returns a plain string (not a dict or Message object)
- ask_agent() propagates the question into the HumanMessage

Mocking strategy:
  create_react_agent is patched at session level in conftest.py, so
  agent_executor is already a MagicMock with a configured invoke() response.
  We use monkeypatch to swap agent_executor per-test for precise assertions.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from unittest.mock import MagicMock, call

import med_agentic_rag.agents.router as router_module
from med_agentic_rag.agents.router import agent_executor, ask_agent


# ── agent_executor ────────────────────────────────────────────────────────────


def test_agent_executor_is_not_none() -> None:
    """agent_executor must be a real object after module initialization."""
    assert agent_executor is not None


# ── ask_agent() ───────────────────────────────────────────────────────────────


def test_ask_agent_returns_string(monkeypatch: pytest.MonkeyPatch) -> None:
    """ask_agent must return a plain str — callers must not unwrap dicts."""
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {
        "messages": [AIMessage(content="42 patients are registered.")]
    }
    monkeypatch.setattr(router_module, "agent_executor", mock_executor)

    result = ask_agent("How many patients?")

    assert isinstance(result, str)


def test_ask_agent_returns_last_message_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """ask_agent must extract .content from the final message in the list."""
    expected = "There are 42 registered patients."
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {
        "messages": [
            HumanMessage(content="How many patients?"),  # intermediate
            AIMessage(content=expected),                 # final answer
        ]
    }
    monkeypatch.setattr(router_module, "agent_executor", mock_executor)

    result = ask_agent("How many patients?")

    assert result == expected


def test_ask_agent_passes_question_in_human_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """ask_agent must wrap the question in a HumanMessage before invoking."""
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {
        "messages": [AIMessage(content="Answer.")]
    }
    monkeypatch.setattr(router_module, "agent_executor", mock_executor)

    ask_agent("What EEG features predict seizures?")

    # Verify the invoke call structure
    args, _ = mock_executor.invoke.call_args
    messages = args[0]["messages"]
    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert messages[0].content == "What EEG features predict seizures?"


def test_ask_agent_calls_executor_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """ask_agent must call invoke exactly once per question."""
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {
        "messages": [AIMessage(content="Answer.")]
    }
    monkeypatch.setattr(router_module, "agent_executor", mock_executor)

    ask_agent("test question")

    assert mock_executor.invoke.call_count == 1
