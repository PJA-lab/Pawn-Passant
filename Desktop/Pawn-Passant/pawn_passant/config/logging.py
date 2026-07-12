"""Logging configuration."""

import logging
import sys

from pawn_passant.config.settings import Settings


def configure_logging(settings: Settings | None = None) -> None:
    """Configure application-wide logging."""
    if settings is None:
        from pawn_passant.config.settings import get_settings

        settings = get_settings()

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)
