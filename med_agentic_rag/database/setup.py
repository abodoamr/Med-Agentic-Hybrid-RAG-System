"""One-time script: load CSV files into PostgreSQL.

Run from the project root:
    python -m med_agentic_rag.database.setup

Why if_exists='replace'?
- For a demo/dev environment this is convenient — re-running always gives a
  clean slate. In production you'd use Alembic migrations instead.
"""

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from med_agentic_rag.config import settings
from med_agentic_rag.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)

# Resolve data/ directory relative to this file's location
# med_agentic_rag/database/setup.py → project root is 2 levels up
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

CSV_TABLES: dict[str, Path] = {
    "patients": DATA_DIR / "patients.csv",
    "doctors": DATA_DIR / "doctors.csv",
    "appointments": DATA_DIR / "appointments.csv",
    "treatments": DATA_DIR / "treatments.csv",
    "billing": DATA_DIR / "billing.csv",
}


def load_csv_to_postgres() -> None:
    """Load all CSV files into PostgreSQL, replacing existing tables."""
    logger.info("Connecting to database: %s", settings.database_url.split("@")[-1])
    engine = create_engine(settings.database_url)

    for table_name, file_path in CSV_TABLES.items():
        if not file_path.exists():
            logger.warning("CSV file not found, skipping: %s", file_path)
            continue

        logger.info("Loading table '%s' from %s...", table_name, file_path.name)
        df = pd.read_csv(file_path)
        df.to_sql(table_name, engine, if_exists="replace", index=False)
        logger.info("Table '%s' created with %d rows.", table_name, len(df))

    logger.info("Database setup complete.")


if __name__ == "__main__":
    load_csv_to_postgres()
