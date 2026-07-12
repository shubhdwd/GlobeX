"""
GlobeX AI — Lead Ranking Agent
================================
Scores and orders verified, enriched leads by overall quality using
an explicit, inspectable rubric.

Sub-scores (all 0-100)
-----------------------
1. **Product relevance** — from verification + enrichment data
2. **Import activity** — from trade dataset volume
3. **Company size** — from enrichment signals
4. **Contact completeness** — fields present / fields expected
5. **Website quality** — verification result
6. **Geographic fit** — country scoring data

The **overall_confidence** is a weighted composite with an explicit
derivation formula logged for every lead — never a single unexplained
number.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from schemas import (
    CompanyEnrichment,
    CountryScore,
    EnrichedLead,
    FieldWithConfidence,
    LeadRankingOutput,
    LeadSubScore,
    RankedLead,
    SourceAttribution,
)
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)


# ── Scoring rubric (weights sum to 1.0) ─────────────────────────────────────

SCORING_RUBRIC: dict[str, float] = {
    "product_relevance": 0.25,
    "import_activity": 0.20,
    "company_size": 0.10,
    "contact_completeness": 0.15,
    "website_quality": 0.15,
    "geographic_fit": 0.15,
}

# Company-size scoring table
_SIZE_SCORES: dict[str, float] = {
    "large": 90.0,
    "medium": 70.0,
    "small": 50.0,
    "micro": 30.0,
}


# ── Individual scoring functions ────────────────────────────────────────────

def _score_product_relevance(lead: EnrichedLead) -> LeadSubScore:
    """Score based on product relevance from verification."""
    score = lead.product_relevance_score * 100
    return LeadSubScore(
        dimension="product_relevance",
        score=min(score, 100.0),
        weight=SCORING_RUBRIC["product_relevance"],
        weighted_score=min(score, 100.0) * SCORING_RUBRIC["product_relevance"],
        reasoning=f"Relevance score from verification: {lead.product_relevance_score:.2f}",
    )


def _score_import_activity(lead: EnrichedLead) -> LeadSubScore:
    """Score based on import volume."""
    if not lead.import_volume or lead.import_volume <= 0:
        return LeadSubScore(
            dimension="import_activity",
            score=20.0,
            weight=SCORING_RUBRIC["import_activity"],
            weighted_score=20.0 * SCORING_RUBRIC["import_activity"],
            reasoning="No import volume data available; baseline score assigned",
        )

    # Log-scale scoring: higher volumes score higher
    import math
    log_vol = math.log10(max(lead.import_volume, 1))
    # Scale: $1K → ~30, $1M → ~60, $100M → ~80, $1B+ → ~90+
    score = min(log_vol * 10, 100.0)

    return LeadSubScore(
        dimension="import_activity",
        score=score,
        weight=SCORING_RUBRIC["import_activity"],
        weighted_score=score * SCORING_RUBRIC["import_activity"],
        reasoning=f"Import volume ${lead.import_volume:,.0f} → log-scaled score {score:.0f}",
    )


def _score_company_size(lead: EnrichedLead) -> LeadSubScore:
    """Score based on enriched company size."""
    size = (lead.enrichment.estimated_size or "").lower()
    score = _SIZE_SCORES.get(size, 40.0)  # Default to between small/medium

    return LeadSubScore(
        dimension="company_size",
        score=score,
        weight=SCORING_RUBRIC["company_size"],
        weighted_score=score * SCORING_RUBRIC["company_size"],
        reasoning=f"Company size '{size or 'unknown'}' → score {score:.0f}",
    )


def _score_contact_completeness(lead: EnrichedLead) -> LeadSubScore:
    """Score based on how many contact fields are present and confident."""
    fields: list[FieldWithConfidence] = [
        lead.website, lead.email, lead.phone, lead.address, lead.linkedin,
    ]
    total_fields = len(fields)

    # Weighted: present + high-confidence fields count more
    field_scores = []
    for f in fields:
        if f.is_present:
            field_scores.append(f.confidence)
        else:
            field_scores.append(0.0)

    avg_score = sum(field_scores) / total_fields if total_fields > 0 else 0
    score = avg_score * 100
    present_count = sum(1 for f in fields if f.is_present)

    return LeadSubScore(
        dimension="contact_completeness",
        score=min(score, 100.0),
        weight=SCORING_RUBRIC["contact_completeness"],
        weighted_score=min(score, 100.0) * SCORING_RUBRIC["contact_completeness"],
        reasoning=f"{present_count}/{total_fields} contact fields present, avg confidence {avg_score:.2f}",
    )


def _score_website_quality(lead: EnrichedLead) -> LeadSubScore:
    """Score based on website verification status."""
    if not lead.website.is_present:
        return LeadSubScore(
            dimension="website_quality",
            score=10.0,
            weight=SCORING_RUBRIC["website_quality"],
            weighted_score=10.0 * SCORING_RUBRIC["website_quality"],
            reasoning="No website available",
        )

    from schemas import VerificationStatus
    if lead.verification_status == VerificationStatus.VERIFIED:
        score = 85.0
        reason = "Website verified and reachable"
    elif lead.verification_status == VerificationStatus.UNVERIFIED:
        score = 40.0
        reason = "Website URL present but not verified as reachable"
    else:
        score = 20.0
        reason = "Website verification failed"

    return LeadSubScore(
        dimension="website_quality",
        score=score,
        weight=SCORING_RUBRIC["website_quality"],
        weighted_score=score * SCORING_RUBRIC["website_quality"],
        reasoning=reason,
    )


def _score_geographic_fit(
    lead: EnrichedLead,
    country_scores: dict[str, CountryScore],
) -> LeadSubScore:
    """Score based on how well the lead's country scored in opportunity analysis."""
    country_key = lead.country.lower()
    cs = country_scores.get(country_key)

    if cs:
        score = cs.composite_score
        reasoning = f"Country '{lead.country}' scored {cs.composite_score:.0f}/100 (rank #{cs.rank})"
    else:
        score = 30.0
        reasoning = f"Country '{lead.country}' not in scored countries; baseline assigned"

    return LeadSubScore(
        dimension="geographic_fit",
        score=score,
        weight=SCORING_RUBRIC["geographic_fit"],
        weighted_score=score * SCORING_RUBRIC["geographic_fit"],
        reasoning=reasoning,
    )


# ── Composite scoring ──────────────────────────────────────────────────────

def _compute_composite(sub_scores: list[LeadSubScore]) -> tuple[float, float, str]:
    """
    Compute composite score and overall confidence.

    Returns: (composite_score, overall_confidence, derivation_string)
    """
    composite = sum(s.weighted_score for s in sub_scores)
    composite = min(composite, 100.0)

    # Confidence: average of per-dimension (score * weight) normalised
    # plus a penalty if any dimension is very low
    weights_sum = sum(s.weight for s in sub_scores)
    if weights_sum > 0:
        confidence = composite / 100.0
    else:
        confidence = 0.0

    # Build derivation string
    parts = []
    for s in sub_scores:
        parts.append(f"{s.dimension}={s.score:.0f}×{s.weight:.2f}={s.weighted_score:.1f}")
    derivation = f"Composite = {' + '.join(parts)} = {composite:.1f}/100"

    return composite, confidence, derivation


# ── Public entry point ─────────────────────────────────────────────────────

async def run_lead_ranking(
    enriched_leads: list[EnrichedLead],
    country_scores: list[CountryScore] | None = None,
    run_id: str = "",
) -> LeadRankingOutput:
    """
    Score and rank all enriched leads.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("lead_ranking", run_id)
    t0 = time.perf_counter()

    # Build country lookup for geographic fit scoring
    cs_lookup: dict[str, CountryScore] = {}
    for cs in (country_scores or []):
        cs_lookup[cs.country.lower()] = cs

    ranked: list[RankedLead] = []
    errors: list[str] = []

    log.info("Lead ranking started", total_leads=len(enriched_leads))

    for lead in enriched_leads:
        try:
            sub_scores = [
                _score_product_relevance(lead),
                _score_import_activity(lead),
                _score_company_size(lead),
                _score_contact_completeness(lead),
                _score_website_quality(lead),
                _score_geographic_fit(lead, cs_lookup),
            ]

            composite, confidence, derivation = _compute_composite(sub_scores)

            ranked.append(
                RankedLead(
                    rank=0,  # Set after sorting
                    discovery_id=lead.discovery_id,
                    company_name=lead.company_name,
                    company_name_normalized=lead.company_name_normalized,
                    country=lead.country,
                    country_code=lead.country_code,
                    website=lead.website,
                    email=lead.email,
                    phone=lead.phone,
                    address=lead.address,
                    linkedin=lead.linkedin,
                    industry=lead.industry,
                    import_volume=lead.import_volume,
                    enrichment=lead.enrichment,
                    sub_scores=sub_scores,
                    composite_score=composite,
                    overall_confidence=confidence,
                    confidence_derivation=derivation,
                    sources=lead.sources,
                )
            )
        except Exception as exc:
            log.error("Lead scoring error", company=lead.company_name, error=str(exc)[:200])
            errors.append(f"{lead.company_name}: {str(exc)[:100]}")

    # Sort by composite score descending, assign ranks
    ranked.sort(key=lambda r: r.composite_score, reverse=True)
    for i, r in enumerate(ranked, 1):
        r.rank = i

    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "Lead ranking complete",
        total_scored=len(ranked),
        top_score=ranked[0].composite_score if ranked else 0,
        bottom_score=ranked[-1].composite_score if ranked else 0,
        duration_ms=round(elapsed, 1),
    )

    # Log the top-5 with their scoring breakdown
    for r in ranked[:5]:
        log.info(
            "Top lead",
            rank=r.rank,
            company=r.company_name,
            score=f"{r.composite_score:.1f}",
            derivation=r.confidence_derivation,
        )

    clear_agent_context()

    return LeadRankingOutput(
        ranked_leads=ranked,
        scoring_rubric=SCORING_RUBRIC,
        total_scored=len(ranked),
        errors=errors,
    )
