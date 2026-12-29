"""Central logging configuration — the ONLY place that configures logging.

Library modules must never call ``logging.basicConfig`` (import-time side
effect); they obtain loggers via ``logging.getLogger``/``structlog.get_logger``
and the entry points (``main()`` functions) call :func:`setup_logging` once
at startup.

structlog is bridged through stdlib logging (``ProcessorFormatter``), so the
PII-masking processor applies to every record regardless of its origin. Full
migration of call sites to the kwargs-style structlog API happens together
with the Logger port (Phase 3 of the CLAUDE.md plan).
"""

import logging
import re
import sys
from typing import Any

import structlog

from rag_ingestion.observability.masking import mask_text

_SECRET_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|passwd|pwd|authorization|credential)"
)


def _mask_event(
    _: Any, __: str, event_dict: structlog.types.EventDict
) -> structlog.types.EventDict:
    """structlog processor: masks PII/secrets in the event and secret-ish keys."""
    event = event_dict.get("event")
    if isinstance(event, str):
        event_dict["event"] = mask_text(event)
    for key in list(event_dict):
        value = event_dict[key]
        if isinstance(value, str) and _SECRET_KEY_RE.search(key):
            event_dict[key] = "***"
    return event_dict


def setup_logging(level: int = logging.INFO, json_logs: bool = False) -> None:
    """Configure structlog + stdlib logging once (idempotent).

    Args:
        level: minimum level for the root logger.
        json_logs: render records as JSON instead of console key-value output.
    """
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            _mask_event,
            renderer,
        ],
        foreign_pre_chain=[
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.format_exc_info,
        ],
    )

    handler: logging.Handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)  # ProcessorFormatter subclasses logging.Formatter

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
