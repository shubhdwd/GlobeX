"""
GlobeX AI — Company Intelligence Agent
========================================
Enriches verified leads with deeper company data drawn from available
trade dataset signals.

Every enriched field is tagged with its source — never fabricated.
"""
from __future__ import annotations

import time
import uuid

from resilience import resilient_http_get
from schemas import (
    CompanyEnrichment,
    CompanyIntelligenceOutput,
    EnrichedLead,
    SourceAttribution,
    VerifiedLead,
)
from utils.config import get_settings
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)
settings = get_settings()


def _estimate_size_from_volume(volume: float | None) -> tuple[str, str]:
    """Rough company size estimate from import volume."""
    if volume is None or volume <= 0:
        return "unknown", "No import volume data"
    if volume > 100_000_000:
        return "large", f"Import volume ${volume:,.0f} suggests large enterprise"
    if volume > 10_000_000:
        return "medium", f"Import volume ${volume:,.0f} suggests medium business"
    if volume > 1_000_000:
        return "small", f"Import volume ${volume:,.0f} suggests small business"
    return "micro", f"Import volume ${volume:,.0f} suggests micro business"


def _build_activity_signals(lead: VerifiedLead) -> list[str]:
    """Infer activity signals from available data."""
    signals = []
    if lead.website.is_present and lead.website.confidence > 0.5:
        signals.append("Active web presence")
    if lead.email.is_present:
        signals.append("Email contact available")
    if lead.phone.is_present:
        signals.append("Phone contact available")
    if lead.linkedin.is_present:
        signals.append("LinkedIn profile available")
    if lead.import_volume and lead.import_volume > 0:
        signals.append(f"Recorded import activity (${lead.import_volume:,.0f})")
    if lead.industry:
        signals.append(f"Industry classified: {lead.industry}")
    return signals


async def _enrich_single_lead(lead: VerifiedLead) -> EnrichedLead:
    """Enrich a single verified lead with available intelligence."""
    size, size_reasoning = _estimate_size_from_volume(lead.import_volume)
    activity_signals = _build_activity_signals(lead)

    # Try to get more info from dataset for this company
    import_summary = None
    if lead.import_volume:
        import_summary = f"Recorded bilateral import volume: ${lead.import_volume:,.0f} {lead.import_volume_unit or 'USD'}"

    enrichment = CompanyEnrichment(
        estimated_size=size if size != "unknown" else None,
        import_history_summary=import_summary,
        activity_signals=activity_signals,
        enrichment_source="globex_dataset",
    )

    return EnrichedLead(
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
        product_relevance_score=lead.product_relevance_score,
        import_volume=lead.import_volume,
        import_volume_unit=lead.import_volume_unit,
        verification_status=lead.verification_status,
        sources=lead.sources,
        overall_confidence=lead.overall_confidence,
        enrichment=enrichment,
    )


# ── Public entry point ─────────────────────────────────────────────────────

async def run_company_intelligence(
    verified_leads: list[VerifiedLead],
    run_id: str = "",
) -> CompanyIntelligenceOutput:
    """
    Enrich all verified leads with deeper company intelligence.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("company_intelligence", run_id)
    t0 = time.perf_counter()

    log.info("Company intelligence started", total_leads=len(verified_leads))

    enriched: list[EnrichedLead] = []
    errors: list[str] = []
    enriched_count = 0

    for lead in verified_leads:
        try:
            enriched_lead = await _enrich_single_lead(lead)
            enriched.append(enriched_lead)
            # Count as enriched if we added any new info
            if enriched_lead.enrichment.estimated_size or enriched_lead.enrichment.activity_signals:
                enriched_count += 1
        except Exception as exc:
            log.error("Enrichment error", company=lead.company_name, error=str(exc)[:200])
            errors.append(f"{lead.company_name}: {str(exc)[:100]}")
            # Still pass the lead forward with empty enrichment
            enriched.append(EnrichedLead(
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
                product_relevance_score=lead.product_relevance_score,
                import_volume=lead.import_volume,
                import_volume_unit=lead.import_volume_unit,
                verification_status=lead.verification_status,
                sources=lead.sources,
                overall_confidence=lead.overall_confidence,
            ))

    total = len(verified_leads)
    enrichment_rate = enriched_count / total if total > 0 else 0.0
    elapsed = (time.perf_counter() - t0) * 1000

    log.info(
        "Company intelligence complete",
        total=total,
        enriched=enriched_count,
        enrichment_rate=f"{enrichment_rate:.0%}",
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()

    return CompanyIntelligenceOutput(
        enriched_leads=enriched,
        enrichment_rate=enrichment_rate,
        errors=errors,
    )
