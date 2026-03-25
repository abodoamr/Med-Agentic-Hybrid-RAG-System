"""Tests for med_agentic_rag.config — Settings validation.

What we're testing:
- Settings can be constructed with explicit values (bypassing .env file)
- Required fields (openai_api_key, pinecone_api_key) raise ValidationError when absent
- Default values are correct
- Environment variables override defaults

Why this matters in interviews:
  "How do you test configuration?" — You test that missing secrets fail fast
  at startup (ValidationError), not silently at runtime (KeyError/None).
"""

import pytest
from pydantic import ValidationError

from med_agentic_rag.config import Settings


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_settings(**overrides) -> Settings:
    """Build a Settings instance with required fields pre-filled.

    Passing values directly to the constructor bypasses .env file loading,
    giving us full control over what the Settings object sees.
    """
    defaults = {
        "openai_api_key": "sk-test-key",
        "pinecone_api_key": "test-pinecone-key",
    }
    return Settings(**{**defaults, **overrides}, _env_file=None)


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_settings_accepts_explicit_values() -> None:
    """Settings can be constructed when all required fields are provided."""
    s = make_settings()
    assert s.openai_api_key == "sk-test-key"
    assert s.pinecone_api_key == "test-pinecone-key"


def test_missing_openai_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing openai_api_key must raise ValidationError at construction time.

    This is 'fail fast' — the app crashes immediately on startup with a clear
    error rather than failing silently on the first API call.

    monkeypatch.delenv removes the key that conftest.py set in os.environ,
    so pydantic-settings can't find it anywhere (env var or .env file).
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="openai_api_key"):
        Settings(pinecone_api_key="test", _env_file=None)


def test_missing_pinecone_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing pinecone_api_key must raise ValidationError at construction time."""
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="pinecone_api_key"):
        Settings(openai_api_key="sk-test", _env_file=None)


def test_default_pinecone_index_name() -> None:
    """Pinecone index name defaults to 'eeg-clinical-index'."""
    s = make_settings()
    assert s.pinecone_index_name == "eeg-clinical-index"


def test_default_llm_model() -> None:
    """LLM model defaults to gpt-4o-mini via OpenRouter."""
    s = make_settings()
    assert s.llm_model == "openai/gpt-4o-mini"


def test_default_tracing_disabled() -> None:
    """LangSmith tracing is off by default — avoids unexpected billing."""
    s = make_settings()
    assert s.langchain_tracing_v2 is False


def test_env_var_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment variable overrides the default field value."""
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4-turbo")
    s = make_settings()
    assert s.llm_model == "openai/gpt-4-turbo"


def test_database_url_can_be_overridden() -> None:
    """DATABASE_URL can be set to any connection string."""
    s = make_settings(database_url="sqlite:///test.db")
    assert s.database_url == "sqlite:///test.db"
