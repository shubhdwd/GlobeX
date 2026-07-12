"""
GlobeX AI — Report Generation Agent
=====================================
Compiles all pipeline outputs into a structured export intelligence
report.  The executive summary is LLM-generated but grounded only in
verified data — every claim cites a source.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime

from schemas import (
    CountryScore,
    IntelligenceReport,
    LeadRankingOutput,
    LeadVerificationOutput,
    MarketIntelligenceOutput,
    ProductProfile,
    RankedLead,
    RejectionReason,
)
from services.llm_service import get_llm
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)


def _build_summary_prompt(
    product: ProductProfile,
    countries: list[CountryScore],
    ranked_leads: list[RankedLead],
    rejections: dict[str, int],
    data_coverage: str | None,
) -> str:
    """Build a grounded prompt for the executive summary."""
    top_countries = countries[:5]
    top_leads = ranked_leads[:5]

    country_section = "\n".join(
        f"  - {cs.country}: composite score {cs.composite_score:.0f}/100 (rank #{cs.rank})"
        for cs in top_countries
    )

    lead_section = "\n".join(
        f"  - {rl.company_name} ({rl.country}): quality score {rl.composite_score:.0f}/100"
        for rl in top_leads
    )

    rejection_section = "\n".join(f"  - {reason}: {count}" for reason, count in rejections.items())

    return f"""Write a concise executive summary (3-4 paragraphs) for an export intelligence report.

IMPORTANT: Only use the verified facts provided below. Do NOT add any information not present here.
Mark any recommendation as "based on available data".

Product: {product.product_name}
Category: {product.category}
HS Code candidates: {', '.join(h.code for h in product.hs_code_candidates[:3]) or 'none identified'}
Data source coverage: {data_coverage or 'GlobeX Internal Trade Dataset'}

Top target markets:
{country_section or '  No markets scored'}

Top qualified leads:
{lead_section or '  No leads qualified'}

Lead rejection summary:
{rejection_section or '  No rejections'}

Total leads discovered: {len(ranked_leads) + sum(rejections.values())}
Total leads qualified: {len(ranked_leads)}

Write the summary in a professional tone suitable for an export manager.
Focus on actionable insights, not generic statements."""


async def run_report_generation(
    product_profile: ProductProfile,
    market_intelligence: MarketIntelligenceOutput | None = None,
    country_scores: list[CountryScore] | None = None,
    lead_ranking: LeadRankingOutput | None = None,
    lead_verification: LeadVerificationOutput | None = None,
    pipeline_metadata: dict | None = None,
    run_id: str = "",
) -> IntelligenceReport:
    """
    Generate the final export intelligence report.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("report_generation", run_id)
    t0 = time.perf_counter()

    log.info("Report generation started", product=product_profile.product_name)

    ranked_leads = lead_ranking.ranked_leads if lead_ranking else []
    scored_countries = country_scores or []

    # Build rejection summary
    rejection_summary: dict[str, int] = {}
    if lead_verification:
        for rej in lead_verification.rejected_leads:
            key = rej.rejection_reason.value
            rejection_summary[key] = rejection_summary.get(key, 0) + 1

    # Generate executive summary via LLM
    data_coverage = market_intelligence.data_coverage if market_intelligence else None
    summary_prompt = _build_summary_prompt(
        product=product_profile,
        countries=scored_countries,
        ranked_leads=ranked_leads,
        rejections=rejection_summary,
        data_coverage=data_coverage,
    )

    exec_summary = ""
    try:
        llm = get_llm(temperature=0.3)
        response = await llm.ainvoke(summary_prompt)
        exec_summary = response.content.strip()
        log.info("Executive summary generated", length=len(exec_summary))
    except Exception as exc:
        log.error("Executive summary generation failed", error=str(exc)[:200])
        # Fallback: build a simple factual summary
        top_c = scored_countries[0].country if scored_countries else "N/A"
        top_l = ranked_leads[0].company_name if ranked_leads else "N/A"
        exec_summary = (
            f"Export intelligence report for {product_profile.product_name} "
            f"({product_profile.category}). "
            f"Top target market: {top_c}. "
            f"Top qualified lead: {top_l}. "
            f"{len(ranked_leads)} leads qualified out of "
            f"{len(ranked_leads) + sum(rejection_summary.values())} discovered. "
            f"Data source: GlobeX Internal Trade Dataset ({data_coverage or 'coverage unknown'})."
        )

    # Collect all sources cited across the pipeline
    source_set: set[str] = {"GlobeX Internal Trade Dataset"}
    for rl in ranked_leads:
        for src in rl.sources:
            source_set.add(src.source_name)

    disclaimers = [
        "HS codes are AI-estimated and should be verified with customs authorities.",
        "Trade data is from the GlobeX internal dataset and may not reflect real-time conditions.",
        "Lead information is based on available data and should be independently verified before business engagement.",
    ]

    elapsed = (time.perf_counter() - t0) * 1000

    report = IntelligenceReport(
        report_id=run_id,
        generated_at=datetime.utcnow(),
        product_profile=product_profile,
        executive_summary=exec_summary,
        market_analysis=scored_countries,
        ranked_leads=ranked_leads,
        rejected_leads_summary=rejection_summary,
        pipeline_metadata=pipeline_metadata or {},
        source_attribution=sorted(source_set),
        disclaimers=disclaimers,
    )

    log.info(
        "Report generation complete",
        report_id=report.report_id,
        countries=len(scored_countries),
        leads=len(ranked_leads),
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()
    return report
