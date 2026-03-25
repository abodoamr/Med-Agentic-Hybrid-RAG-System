"""Application settings loaded from environment variables or a .env file.

Why pydantic-settings?
- All config is typed and validated at startup → fail fast on missing/bad values.
- No scattered os.getenv() calls — one central source of truth.
- Automatic .env file loading without manual python-dotenv calls.

Usage:
    from med_agentic_rag.config import settings

    db_url = settings.database_url  # type-checked str
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated application configuration.

    Required fields (no default) raise a ValidationError at startup if the
    corresponding environment variable is missing — preventing silent failures.
    """

    # ── Required: API credentials ──────────────────────────────────────────────
    openai_api_key: str
    pinecone_api_key: str

    # ── Database ───────────────────────────────────────────────────────────────
    # Default matches docker-compose.yml for local development.
    # Always override DATABASE_URL in staging/production environments.
    database_url: str = "postgresql://admin:strongpassword123@localhost:5432/hospital_db"

    # ── OpenRouter / OpenAI ────────────────────────────────────────────────────
    openai_api_base: str = "https://openrouter.ai/api/v1"
    llm_model: str = "openai/gpt-4o-mini"
    embedding_model: str = "openai/text-embedding-3-small"

    # ── Pinecone ───────────────────────────────────────────────────────────────
    pinecone_index_name: str = "eeg-clinical-index"

    # ── LangSmith observability (optional) ────────────────────────────────────
    langchain_tracing_v2: bool = False
    langchain_endpoint: str = "https://api.smith.langchain.com"
    langchain_api_key: str = ""
    langchain_project: str = "Hospital_RAG_Agent"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # DATABASE_URL and database_url both work
    )


# Single shared instance — import this everywhere instead of re-instantiating.
settings = Settings()
