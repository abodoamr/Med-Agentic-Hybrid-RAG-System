"""One-time script: chunk the EEG research PDF and index it into Pinecone.

Run from the project root:
    python -m med_agentic_rag.database.vector_store

Chunking strategy:
- chunk_size=1000 chars: long enough for semantic coherence, short enough for
  precise retrieval. Longer chunks → more context but noisier retrieval.
- chunk_overlap=200 chars: prevents losing context at chunk boundaries
  (e.g., a sentence split across two chunks).
"""

from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from med_agentic_rag.config import settings
from med_agentic_rag.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PDF_PATH = DATA_DIR / "docs" / "AuraAlert-FinalDoc (1).pdf"


def index_pdf_to_pinecone() -> None:
    """Load, chunk, embed, and upload the EEG research PDF to Pinecone."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    # 1. Load
    logger.info("Loading PDF: %s", PDF_PATH.name)
    loader = PyMuPDFLoader(str(PDF_PATH))
    documents = loader.load()
    logger.info("Loaded %d pages.", len(documents))

    # 2. Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split into %d chunks.", len(chunks))

    # 3. Embed + upload
    embeddings = OpenAIEmbeddings(
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_api_base,
        model=settings.embedding_model,
    )

    logger.info(
        "Uploading to Pinecone index '%s' (this may take 1-2 minutes)...",
        settings.pinecone_index_name,
    )
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=settings.pinecone_index_name,
    )
    logger.info("Pinecone index ready.")


if __name__ == "__main__":
    index_pdf_to_pinecone()
