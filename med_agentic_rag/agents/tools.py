"""Tool definitions for the hybrid RAG agent.

Two tools are exposed:
1. eeg_clinical_research_tool — semantic search over EEG research PDF (Pinecone)
2. sql_tools — auto-generated SQL query tools (PostgreSQL via LangChain toolkit)

Why two separate tools?
- The agent (ReAct loop) decides at runtime which tool(s) to call based on the
  question. Structured questions ("how many patients?") go to SQL; research
  questions ("what EEG features predict seizures?") go to Pinecone. Complex
  questions trigger both.
"""

from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from med_agentic_rag.config import settings
from med_agentic_rag.logging_config import get_logger

logger = get_logger(__name__)

# ── Shared LLM ────────────────────────────────────────────────────────────────
# temperature=0 → deterministic SQL generation (no hallucinated column names)
llm = ChatOpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name=settings.llm_model,
    temperature=0,
)

# ── Tool 1: Unstructured data (Pinecone vector search) ───────────────────────
logger.info("Connecting to Pinecone index '%s'...", settings.pinecone_index_name)

embeddings = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model=settings.embedding_model,
)

vectorstore = PineconeVectorStore(
    index_name=settings.pinecone_index_name,
    embedding=embeddings,
    pinecone_api_key=settings.pinecone_api_key,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


@tool
def eeg_clinical_research_tool(query: str) -> str:
    """Search the EEG and epilepsy research document database.

    Use this tool ONLY for questions about:
    - EEG signal processing techniques
    - Seizure prediction methods
    - Clinical research findings on epilepsy
    - AuraAlert system features

    Do NOT use for patient records, appointments, or billing data.

    Args:
        query: A natural language research question.

    Returns:
        Relevant text passages from the EEG research corpus.
    """
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)


pdf_tool = eeg_clinical_research_tool

# ── Tool 2: Structured data (PostgreSQL via SQLDatabaseToolkit) ───────────────
logger.info("Connecting to PostgreSQL at %s...", settings.database_url.split("@")[-1])

db = SQLDatabase.from_uri(settings.database_url)
sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
sql_tools = sql_toolkit.get_tools()

logger.info("Tools initialized: 1 vector tool + %d SQL tools", len(sql_tools))
