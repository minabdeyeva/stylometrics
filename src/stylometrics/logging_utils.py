"""Logging configuration shared by CLI, API and tests."""

from __future__ import annotations

import logging
import os

DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: str | int | None = None) -> None:
    """Configure root logging from ``STYLOMETRICS_LOG_LEVEL`` (default INFO)."""
    raw = level if level is not None else os.getenv("STYLOMETRICS_LOG_LEVEL", "INFO")
    if isinstance(raw, str):
        numeric = getattr(logging, raw.upper(), None)
        numeric_level = numeric if isinstance(numeric, int) else logging.INFO
    else:
        numeric_level = raw
    logging.basicConfig(level=numeric_level, format=DEFAULT_FORMAT)
    logging.getLogger("stylometrics").setLevel(numeric_level)


__all__ = ["configure_logging", "DEFAULT_FORMAT"]
