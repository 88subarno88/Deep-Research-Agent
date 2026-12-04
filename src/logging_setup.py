"""
Logging configuration for the entry points (CLI demo, eval runner, UI).

Library modules only create loggers with logging.getLogger(__name__); they
never configure handlers, so importing them has no side effects.
"""

from __future__ import annotations

import logging

from src.config import settings

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(level: str | None = None) -> None:
    """Send logs to stderr at LOG_LEVEL (default INFO)."""
    logging.basicConfig(
        level=(level or settings.log_level).upper(), format=_FORMAT, datefmt="%H:%M:%S"
    )
    # httpx logs every request at INFO; that drowns out the agent's own messages.
    logging.getLogger("httpx").setLevel(logging.WARNING)
