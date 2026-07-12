"""
GlobeX AI — Product Understanding Agent
=========================================
Parses the user's product/service input into a structured product
profile: category, HS code candidates, key attributes, target use
cases.

This is the first agent in the pipeline — everything downstream
depends on the product profile it produces.
"""
from __future__ import annotations

import time
import uuid

from schemas import HSCodeCandidate, ProductProfile, SourceAttribution
from services.llm_service import invoke_llm_json
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)


async def run_product_understanding(
    user_query: str,
    session_context: dict | None = None,
    run_id: str = "",
) -> ProductProfile:
    """
    Parse a user's product/service description into a structured
    ``ProductProfile``.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("product_understanding", run_id)
    t0 = time.perf_counter()

    log.info("Product understanding started", query=user_query[:100])

    # Build context from session if available
    context_hints = ""
    if session_context:
        parts = []
        if session_context.get("company_name"):
            parts.append(f"Company: {session_context['company_name']}")
        if session_context.get("product_category"):
            parts.append(f"Previous product: {session_context['product_category']}")
        if session_context.get("destination_country"):
            parts.append(f"Target country: {session_context['destination_country']}")
        context_hints = "\n".join(parts)

    prompt = f"""You are an expert international trade product analyst.

Analyse the following user query and extract a structured product profile
for export market intelligence.

User Query: {user_query}
{f"Additional Context: {context_hints}" if context_hints else ""}

Respond ONLY with a JSON object (no markdown, no explanation):
{{
  "product_name": "<precise product name, e.g. 'organic Basmati rice'>",
  "category": "<broad trade category, e.g. 'food grains', 'textiles', 'electronics'>",
  "subcategory": "<specific subcategory or null>",
  "hs_code_candidates": [
    {{
      "code": "<6-8 digit HS code>",
      "description": "<official HS heading description>",
      "confidence": <0.0 to 1.0>
    }}
  ],
  "key_attributes": ["<attribute 1>", "<attribute 2>"],
  "target_use_cases": ["<use case 1>", "<use case 2>"],
  "target_regions": ["<region or country if mentioned>"],
  "confidence": <0.0 to 1.0, how confident you are in this profile>
}}

Rules:
- Extract the MOST SPECIFIC product name from the query.
- HS codes are AI-estimated — mark confidence accordingly (never 1.0).
- If the query is vague, do your best but set confidence low.
- Do NOT invent products not mentioned in the query."""

    result = await invoke_llm_json(prompt)

    elapsed = (time.perf_counter() - t0) * 1000

    if "_llm_parse_failed" in result:
        log.warning("Product understanding LLM parse failed, using fallback")
        profile = ProductProfile(
            product_name=user_query.strip()[:100],
            category="general",
            confidence=0.3,
            source=SourceAttribution(
                source_name="fallback_extraction",
                source_type="ai_estimated",
                query_used=user_query[:100],
            ),
        )
    else:
        # Build HS code candidates
        hs_candidates = []
        for hc in result.get("hs_code_candidates", []):
            hs_candidates.append(
                HSCodeCandidate(
                    code=str(hc.get("code", "")),
                    description=hc.get("description", ""),
                    confidence=min(float(hc.get("confidence", 0.5)), 0.9),
                    source="ai_estimated",
                )
            )

        profile = ProductProfile(
            product_name=result.get("product_name", user_query.strip()[:100]),
            category=result.get("category", "general"),
            subcategory=result.get("subcategory"),
            hs_code_candidates=hs_candidates,
            key_attributes=result.get("key_attributes", []),
            target_use_cases=result.get("target_use_cases", []),
            target_regions=result.get("target_regions", []),
            confidence=float(result.get("confidence", 0.5)),
            source=SourceAttribution(
                source_name="product_understanding_agent",
                source_type="ai_estimated",
                query_used=user_query[:100],
            ),
        )

    log.info(
        "Product understanding complete",
        product=profile.product_name,
        category=profile.category,
        hs_candidates=len(profile.hs_code_candidates),
        confidence=profile.confidence,
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()
    return profile
