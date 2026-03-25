"""Shared pytest fixtures and session-level patches.

CRITICAL DESIGN NOTE — why patches are started at module level (not in fixtures):

tools.py executes real I/O at IMPORT TIME:
    vectorstore = PineconeVectorStore(...)   # would call Pinecone API
    db = SQLDatabase.from_uri(...)           # would open a DB connection

pytest imports conftest.py first, before any test file. If we start patches
here (at module level, not inside a fixture), they are active when any test
file later imports med_agentic_rag code — so the real I/O calls never happen.

The golden rule of unittest.mock:
    Patch where the name is LOOKED UP, not where it is defined.

tools.py does:  from langchain_pinecone import PineconeVectorStore
So we patch:    langchain_pinecone.PineconeVectorStore   ← source module
When tools.py runs that import, it reads langchain_pinecone.PineconeVectorStore
which is now our mock. The real class is never loaded into tools.py's namespace.
"""

# ── Step 1: Fake credentials ──────────────────────────────────────────────────
# Must happen BEFORE pydantic-settings instantiates Settings (which happens
# when config.py is imported, which happens when any project module is imported).
import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-openai-key-for-tests")
os.environ.setdefault("PINECONE_API_KEY", "test-fake-pinecone-key-for-tests")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

# ── Step 2: Patch external services BEFORE project imports ────────────────────
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

# Each patcher targets the name in the SOURCE module (where tools.py/router.py
# import from). patch().start() keeps the patch alive for the whole session.
_patcher_pinecone = patch("langchain_pinecone.PineconeVectorStore")
_patcher_embeddings = patch("langchain_openai.OpenAIEmbeddings")
_patcher_chat_openai = patch("langchain_openai.ChatOpenAI")
_patcher_sql_db = patch("langchain_community.utilities.SQLDatabase")
_patcher_sql_toolkit = patch("langchain_community.agent_toolkits.SQLDatabaseToolkit")
_patcher_react_agent = patch("langgraph.prebuilt.create_react_agent")

mock_pinecone_cls = _patcher_pinecone.start()
mock_embeddings_cls = _patcher_embeddings.start()
mock_chat_cls = _patcher_chat_openai.start()
mock_sql_db_cls = _patcher_sql_db.start()
mock_toolkit_cls = _patcher_sql_toolkit.start()
mock_react_cls = _patcher_react_agent.start()

# ── Configure mock return values ───────────────────────────────────────────────

# Pinecone retriever returns one fake EEG document
_FAKE_DOCS = [
    Document(page_content="EEG signals at 3-7 Hz frequency bands indicate seizure onset.")
]
mock_pinecone_cls.return_value.as_retriever.return_value.invoke.return_value = _FAKE_DOCS

# SQL toolkit returns two fake tool objects
_FAKE_SQL_TOOLS = [MagicMock(name="sql_db_query"), MagicMock(name="sql_db_schema")]
mock_toolkit_cls.return_value.get_tools.return_value = _FAKE_SQL_TOOLS

# ReAct agent returns a valid message dict (same shape as the real LangGraph output)
_FAKE_AGENT_ANSWER = "There are 50 patients registered in the hospital."
mock_react_cls.return_value.invoke.return_value = {
    "messages": [AIMessage(content=_FAKE_AGENT_ANSWER)]
}

# ── Step 3: Project imports are now safe ──────────────────────────────────────
import pytest
from fastapi.testclient import TestClient

from med_agentic_rag.app import app


# ── Shared fixtures ───────────────────────────────────────────────────────────


@pytest.fixture()
def client() -> TestClient:
    """FastAPI test client.

    TestClient runs the ASGI app in-process — no real HTTP server.
    It also triggers the lifespan (startup/shutdown), which imports
    the agent. Since patches are active, no real connections are made.
    """
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def fake_answer() -> str:
    """The canned answer the mock agent returns — use this to assert API responses."""
    return _FAKE_AGENT_ANSWER


@pytest.fixture()
def fake_docs() -> list[Document]:
    """The canned documents the mock Pinecone retriever returns."""
    return _FAKE_DOCS
