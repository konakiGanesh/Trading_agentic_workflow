"""
app/utils/logger.py
===================
Structured JSON logger for the entire application.

Features:
- JSON log output for machine parsing (Grafana/Loki)
- Human-readable console output in development
- Per-module child loggers
- Trade-specific audit logger (separate file)
- Sensitive field masking
"""
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

# ── Create log directory ──────────────────────────────────────────────────────
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

_SENSITIVE_KEYS = frozenset(
    {"access_token", "password", "secret", "api_key", "token", "authorization"}
)


def _mask_sensitive(_, __, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Structlog processor: redact sensitive keys."""
    for key in list(event_dict.keys()):
        if any(s in key.lower() for s in _SENSITIVE_KEYS):
            event_dict[key] = "***REDACTED***"
    return event_dict


def configure_logging(log_level: str = "INFO", debug: bool = False) -> None:
    """
    Configure structlog + stdlib logging.
    Call once at application startup.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _mask_sensitive,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if debug:
        # Colourful human output in dev
        renderer: Any = structlog.dev.ConsoleRenderer(colors=True)
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=shared_processors + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=renderer,
        foreign_pre_chain=shared_processors,
    )

    # ── Console handler ───────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # ── File handler (JSON) ───────────────────────────────────
    file_handler = logging.FileHandler(LOG_DIR / "app.log")
    file_handler.setFormatter(structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(),
        foreign_pre_chain=shared_processors,
    ))

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.setLevel(level)

    # ── Audit / Trade log (separate file, always JSON) ────────
    _setup_audit_logger()


def _setup_audit_logger() -> None:
    """Dedicated audit logger that writes every trade action."""
    audit = logging.getLogger("trading.audit")
    audit.propagate = False
    audit.setLevel(logging.INFO)

    handler = logging.FileHandler(LOG_DIR / "audit.log")
    handler.setFormatter(logging.Formatter(
        '{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}'
    ))
    audit.addHandler(handler)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a module-level structlog logger."""
    return structlog.get_logger(name)


def get_audit_logger() -> logging.Logger:
    """Return the dedicated audit logger."""
    return logging.getLogger("trading.audit")
