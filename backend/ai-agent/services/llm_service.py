"""
GlobeX AI — Centralised LLM Service
=====================================
Exports shared LLM instances across all agents.
Configured to use Groq for generation and classification,
with proper retry/backoff and structured response wrapping.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from langchain_groq import ChatGroq

from utils.config import get_settings
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()


@dataclass
class LLMResponse:
    """Uniform wrapper for LLM call results."""
    content: str
    success: bool = True
    error: str | None = None
    model: str = ""
    usage: dict[str, int] | None = None


def get_llm(temperature: float = 0.3) -> ChatGroq:
    """
    Returns the main Groq LLM instance for response generation.
    Uses 3 retries with exponential backoff for transient failures.
    """
    api_key = settings.groq_api_key or os.getenv("GROQ_API_KEY")
    model = settings.groq_model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    if not api_key:
        log.error("GROQ_API_KEY is not set. LLM initialisation will fail.")

    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=2048,
        timeout=15,
        max_retries=3,
    )


def get_classifier_llm(temperature: float = 0.0) -> ChatGroq:
    """
    Returns a specialised Groq LLM for deterministic tasks:
    intent classification, entity extraction, tool argument parsing.
    """
    api_key = settings.groq_api_key or os.getenv("GROQ_API_KEY")
    model = settings.groq_model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=1024,
        timeout=12,
        max_retries=3,
    )


async def invoke_llm_json(
    prompt: str,
    llm: ChatGroq | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """
    Invoke an LLM and parse the response as JSON.

    Handles the common pattern of:
      1. Send prompt
      2. Strip markdown code fences
      3. Parse JSON
      4. Retry on parse failure (the LLM may produce better JSON on retry)

    Returns the parsed dict on success, or a dict with ``"error"`` key on
    failure.
    """
    if llm is None:
        llm = get_classifier_llm(temperature=0.0)

    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = await llm.ainvoke(prompt)
            raw = response.content.strip()
            # Strip markdown code fences that LLMs love to add
            raw = re.sub(r"```(?:json)?|```", "", raw).strip()
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            last_error = f"JSON parse failed (attempt {attempt}): {str(exc)[:100]}"
            log.warning(
                "LLM JSON parse failed",
                attempt=attempt,
                error=last_error,
                raw_preview=raw[:200] if raw else "",
            )
        except Exception as exc:
            last_error = f"LLM call failed (attempt {attempt}): {str(exc)[:100]}"
            log.error("LLM invocation error", attempt=attempt, error=last_error)

    log.error("LLM JSON extraction exhausted retries", retries=max_retries, last_error=last_error)
    return {"error": last_error, "_llm_parse_failed": True}
