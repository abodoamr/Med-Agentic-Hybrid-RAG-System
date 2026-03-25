"""Structured logging configuration.

Why replace print() with logging?
- Log levels (DEBUG/INFO/WARNING/ERROR) let you filter noise in production.
- Timestamps and module names make log lines parseable by tools like Grafana.
- Works seamlessly with cloud logging aggregators (CloudWatch, Datadog, etc.).

Usage:
    from med_agentic_rag.logging_config import get_logger

    logger = get_logger(__name__)
    logger.info("Agent received question", extra={"question_len": len(q)})
"""

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with a human-readable format.

    Call once at application startup (e.g., in app.py lifespan handler).
    Subsequent calls are idempotent — existing handlers are cleared first.
    """
    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger — pass __name__ from the calling module."""
    return logging.getLogger(name)
