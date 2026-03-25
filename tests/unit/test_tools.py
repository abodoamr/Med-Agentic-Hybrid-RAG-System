"""Tests for med_agentic_rag.agents.tools.

What we're testing:
- eeg_clinical_research_tool passes the query to the retriever
- eeg_clinical_research_tool formats multiple documents correctly
- sql_tools is a non-empty list (toolkit integration)

Mocking strategy:
  The conftest.py session patches replaced PineconeVectorStore with a Mock
  before tools.py was imported. So `tools.retriever` is already a Mock.
  We use monkeypatch.setattr to swap the module-level `retriever` variable
  for each test, giving us per-test control over what documents are returned.

Why mock the retriever instead of mocking at a higher level?
  We want to test the tool FUNCTION in isolation — just the logic of
  "call retriever → join results". The retriever itself is tested by Pinecone.
"""

import pytest
from langchain_core.documents import Document
from unittest.mock import MagicMock

import med_agentic_rag.agents.tools as tools_module
from med_agentic_rag.agents.tools import eeg_clinical_research_tool, sql_tools


# ── eeg_clinical_research_tool ────────────────────────────────────────────────


def test_eeg_tool_passes_query_to_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool must forward the exact query string to retriever.invoke()."""
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content="Some EEG text.")]
    monkeypatch.setattr(tools_module, "retriever", mock_retriever)

    eeg_clinical_research_tool.invoke("seizure prediction techniques")

    mock_retriever.invoke.assert_called_once_with("seizure prediction techniques")


def test_eeg_tool_returns_joined_page_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiple retrieved documents are joined with double newlines."""
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="First passage about EEG."),
        Document(page_content="Second passage about seizures."),
    ]
    monkeypatch.setattr(tools_module, "retriever", mock_retriever)

    result = eeg_clinical_research_tool.invoke("EEG features")

    assert result == "First passage about EEG.\n\nSecond passage about seizures."


def test_eeg_tool_handles_single_document(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single retrieved document is returned without extra newlines."""
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content="Only one doc.")]
    monkeypatch.setattr(tools_module, "retriever", mock_retriever)

    result = eeg_clinical_research_tool.invoke("query")

    assert result == "Only one doc."


def test_eeg_tool_handles_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """When Pinecone returns no documents the tool returns an empty string."""
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = []
    monkeypatch.setattr(tools_module, "retriever", mock_retriever)

    result = eeg_clinical_research_tool.invoke("query with no matches")

    assert result == ""


# ── sql_tools ────────────────────────────────────────────────────────────────


def test_sql_tools_is_a_list() -> None:
    """SQLDatabaseToolkit.get_tools() must return a list."""
    assert isinstance(sql_tools, list)


def test_sql_tools_is_not_empty() -> None:
    """At least one SQL tool must be registered (query tool at minimum)."""
    assert len(sql_tools) > 0
