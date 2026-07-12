"""
GlobeX AI — Resilience Layer
==============================
Centralised retry / back-off / circuit-breaker logic shared by every
agent so they all handle transient failures consistently.

Key design decisions
--------------------
* **Transient vs. permanent errors** are classified explicitly.  Transient
  errors (network, timeout, rate-limit) are retried with exponential
  back-off.  Permanent errors (auth, 404, validation) are logged and
  surfaced immediately.
* ``SourceResult`` wraps every external call so agents always receive a
  uniform envelope with status, timing, and error info — no raw
  exceptions leak across agent boundaries.
* ``retry_with_backoff`` is an *async decorator* so agents add retry
  logic with a single annotation rather than reimplementing loops.
"""
from __future__ import annotations

import asyncio
import functools
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, TypeVar

import httpx

from utils.logger import get_logger

log = get_logger(__name__)

T = TypeVar("T")


# ── Error classification ────────────────────────────────────────────────────

class ErrorCategory(str, Enum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    UNKNOWN = "unknown"


# Exceptions / HTTP status codes we treat as transient (safe to retry)
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}

TRANSIENT_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.PoolTimeout,
    ConnectionError,
    asyncio.TimeoutError,
    OSError,
)


def classify_error(exc: Exception) -> ErrorCategory:
    """Determine whether an error is transient (retryable) or permanent."""
    if isinstance(exc, TRANSIENT_EXCEPTIONS):
        return ErrorCategory.TRANSIENT

    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code in TRANSIENT_HTTP_CODES:
            return ErrorCategory.TRANSIENT
        return ErrorCategory.PERMANENT

    # Rate-limit strings from LLM providers
    err_str = str(exc).lower()
    if any(kw in err_str for kw in ("rate limit", "rate_limit", "too many requests", "quota")):
        return ErrorCategory.TRANSIENT
    if any(kw in err_str for kw in ("timeout", "timed out", "connect")):
        return ErrorCategory.TRANSIENT

    return ErrorCategory.UNKNOWN


# ── SourceResult — uniform wrapper for external calls ───────────────────────

@dataclass
class SourceResult:
    """Envelope for any external data fetch."""
    source_name: str
    success: bool
    data: Any = None
    error: str | None = None
    error_category: ErrorCategory | None = None
    duration_ms: float = 0.0
    retries_used: int = 0
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_log_dict(self) -> dict:
        return {
            "source": self.source_name,
            "success": self.success,
            "error": self.error,
            "error_category": self.error_category.value if self.error_category else None,
            "duration_ms": round(self.duration_ms, 1),
            "retries": self.retries_used,
        }


# ── Retry decorator ────────────────────────────────────────────────────────

def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    transient_only: bool = True,
    source_name: str = "unknown",
):
    """
    Async decorator that retries transient failures with exponential
    back-off.  Permanent failures raise immediately.

    Usage::

        @retry_with_backoff(max_retries=3, source_name="trade_api")
        async def fetch_partners(...):
            ...
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> SourceResult:
            last_exc: Exception | None = None
            retries = 0

            for attempt in range(1, max_retries + 1):
                t0 = time.perf_counter()
                try:
                    result = await fn(*args, **kwargs)
                    elapsed = (time.perf_counter() - t0) * 1000
                    return SourceResult(
                        source_name=source_name,
                        success=True,
                        data=result,
                        duration_ms=elapsed,
                        retries_used=retries,
                    )
                except Exception as exc:
                    elapsed = (time.perf_counter() - t0) * 1000
                    category = classify_error(exc)
                    last_exc = exc
                    retries += 1

                    log.warning(
                        "Source call failed",
                        source=source_name,
                        attempt=attempt,
                        max_retries=max_retries,
                        error=str(exc)[:200],
                        category=category.value,
                        duration_ms=round(elapsed, 1),
                    )

                    if transient_only and category == ErrorCategory.PERMANENT:
                        return SourceResult(
                            source_name=source_name,
                            success=False,
                            error=str(exc),
                            error_category=category,
                            duration_ms=elapsed,
                            retries_used=retries,
                        )

                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                        log.info(
                            "Retrying after backoff",
                            source=source_name,
                            delay_s=round(delay, 1),
                            next_attempt=attempt + 1,
                        )
                        await asyncio.sleep(delay)

            # All retries exhausted
            return SourceResult(
                source_name=source_name,
                success=False,
                error=str(last_exc) if last_exc else "max retries exceeded",
                error_category=classify_error(last_exc) if last_exc else ErrorCategory.UNKNOWN,
                duration_ms=0.0,
                retries_used=retries,
            )

        return wrapper

    return decorator


# ── HTTP helper with built-in resilience ────────────────────────────────────

async def resilient_http_get(
    url: str,
    params: dict | None = None,
    timeout: float = 10.0,
    source_name: str = "http",
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
) -> SourceResult:
    """
    Convenience wrapper for GET requests with retry and structured result.
    Use this instead of raw ``httpx.AsyncClient.get`` in agent code.
    """
    last_exc: Exception | None = None
    retries = 0

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                elapsed = (time.perf_counter() - t0) * 1000
                return SourceResult(
                    source_name=source_name,
                    success=True,
                    data=resp.json(),
                    duration_ms=elapsed,
                    retries_used=retries,
                )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            category = classify_error(exc)
            last_exc = exc
            retries += 1

            log.warning(
                "HTTP GET failed",
                url=url,
                source=source_name,
                attempt=attempt,
                error=str(exc)[:200],
                category=category.value,
            )

            if category == ErrorCategory.PERMANENT:
                return SourceResult(
                    source_name=source_name,
                    success=False,
                    error=str(exc),
                    error_category=category,
                    duration_ms=elapsed,
                    retries_used=retries,
                )

            if attempt < max_retries:
                delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                await asyncio.sleep(delay)

    return SourceResult(
        source_name=source_name,
        success=False,
        error=str(last_exc) if last_exc else "max retries exceeded",
        error_category=ErrorCategory.UNKNOWN,
        duration_ms=0.0,
        retries_used=retries,
    )


async def resilient_http_head(
    url: str,
    timeout: float = 5.0,
    source_name: str = "http_head",
    max_retries: int = 2,
) -> SourceResult:
    """
    HEAD request used by the verification agent to check if a URL responds.
    Lighter than a full GET — we only care about reachability.
    """
    last_exc: Exception | None = None
    retries = 0

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": "GlobeX-AI/1.0 (export-intelligence)"},
            ) as client:
                resp = await client.head(url)
                elapsed = (time.perf_counter() - t0) * 1000
                return SourceResult(
                    source_name=source_name,
                    success=resp.status_code < 400,
                    data={"status_code": resp.status_code, "url": str(resp.url)},
                    duration_ms=elapsed,
                    retries_used=retries,
                )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            last_exc = exc
            retries += 1
            if attempt < max_retries:
                await asyncio.sleep(1.0)

    return SourceResult(
        source_name=source_name,
        success=False,
        error=str(last_exc) if last_exc else "unreachable",
        error_category=ErrorCategory.TRANSIENT,
        duration_ms=0.0,
        retries_used=retries,
    )


# ── Parallel source execution with failure isolation ────────────────────────

async def execute_sources_parallel(
    source_fns: list[tuple[str, Callable[..., Any]]],
) -> list[SourceResult]:
    """
    Run multiple source callables in parallel.  Each source is wrapped so
    a failure in one never affects the others — the pipeline collects
    partial results from whichever sources succeed.

    ``source_fns`` is a list of ``(source_name, async_callable)`` tuples.
    Each callable must accept no arguments (use ``functools.partial`` to
    bind params beforehand).
    """

    async def _safe_call(name: str, fn: Callable) -> SourceResult:
        t0 = time.perf_counter()
        try:
            data = await fn()
            elapsed = (time.perf_counter() - t0) * 1000
            return SourceResult(source_name=name, success=True, data=data, duration_ms=elapsed)
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            log.error("Parallel source failed", source=name, error=str(exc)[:200])
            return SourceResult(
                source_name=name,
                success=False,
                error=str(exc),
                error_category=classify_error(exc),
                duration_ms=elapsed,
            )

    tasks = [_safe_call(name, fn) for name, fn in source_fns]
    return await asyncio.gather(*tasks)
