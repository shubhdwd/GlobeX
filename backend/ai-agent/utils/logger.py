"""
GlobeX AI — Structured Logger
===============================
Produces JSON-structured logs in production so they can be queried /
aggregated across runs.  Falls back to human-readable console output
in development.

Every log line includes ``agent_name`` and ``run_id`` when set via
``structlog.contextvars``, so you can filter all logs from a specific
pipeline run or a specific agent.
"""
from __future__ import annotations

import logging
import os

import structlog


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure structlog for the entire application.

    In **production** (``APP_ENV != development``):
      - JSON lines to stdout (machine-parseable, queryable).

    In **development** (``APP_ENV == development`` or unset):
      - Coloured console output for readability.
    """
    env = os.getenv("APP_ENV", "development").lower()
    is_dev = env == "development"

    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    # Shared processors used in both modes
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]

    if is_dev:
        # Human-readable coloured output for local development
        shared_processors.append(structlog.dev.ConsoleRenderer())
    else:
        # Machine-readable JSON for production (queryable / aggregatable)
        shared_processors.append(structlog.processors.JSONRenderer())

    structlog.configure(
        processors=shared_processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO),
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a bound logger pre-tagged with the module name."""
    return structlog.get_logger(name)


def bind_agent_context(agent_name: str, run_id: str) -> None:
    """
    Inject ``agent_name`` and ``run_id`` into the structlog context so
    every subsequent log line in this async context carries them.

    Call this at the start of each agent invocation.
    """
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        agent_name=agent_name,
        run_id=run_id,
    )


def clear_agent_context() -> None:
    """Remove agent context vars (call at end of agent invocation)."""
    structlog.contextvars.clear_contextvars()
