"""
GlobeX AI — Market Intelligence Agent
=======================================
Surfaces macro market signals (import/export trends, trade agreements,
demand indicators) relevant to the product profile, per candidate
country/region.

Every signal cites its source — if a claim can't be tied to a
tool-derived source it is marked ``source_type="ai_estimated"``.
"""
from __future__ import annotations

import time
import uuid

from resilience import resilient_http_get
from schemas import (
    MarketIntelligenceOutput,
    MarketSignal,
    ProductProfile,
    SourceAttribution,
)
from utils.config import get_settings
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)
settings = get_settings()


async def _fetch_opportunities(product: str, limit: int) -> list[dict]:
    """Fetch market opportunities from the internal trade dataset."""
    result = await resilient_http_get(
        url=f"{settings.internal_api_url}/opportunities",
        params={"limit": limit, "product": product},
        source_name="globex_opportunities",
        max_retries=settings.retry_max_attempts,
        base_delay=settings.retry_base_delay,
    )
    if result.success and result.data:
        data = result.data
        if isinstance(data, dict):
            return data.get("data", [])
        if isinstance(data, list):
            return data
    return []


async def _fetch_destinations(limit: int) -> list[dict]:
    """Fetch top export destinations from the internal trade dataset."""
    result = await resilient_http_get(
        url=f"{settings.internal_api_url}/destinations",
        params={"limit": limit},
        source_name="globex_destinations",
        max_retries=settings.retry_max_attempts,
        base_delay=settings.retry_base_delay,
    )
    if result.success and result.data:
        data = result.data
        if isinstance(data, dict):
            return data.get("data", data.get("destinations", []))
        if isinstance(data, list):
            return data
    return []


async def _fetch_dataset_stats() -> dict:
    """Fetch dataset metadata (years, countries, record count)."""
    result = await resilient_http_get(
        url=f"{settings.internal_api_url}/stats",
        source_name="globex_stats",
        max_retries=2,
    )
    if result.success and result.data:
        data = result.data
        if isinstance(data, dict):
            return data.get("data", data)
    return {}


def _opportunity_to_signals(opp: dict) -> list[MarketSignal]:
    """Convert one opportunity record to a list of market signals."""
    country = opp.get("country", "Unknown")
    country_code = opp.get("countryCode") or opp.get("country_code")
    source = SourceAttribution(
        source_name="GlobeX Internal Trade Dataset",
        source_type="dataset",
        query_used=f"opportunities for {country}",
    )

    signals = []

    if opp.get("demandScore") is not None:
        signals.append(MarketSignal(
            country=country,
            country_code=country_code,
            signal_type="demand_indicator",
            metric_name="demand_score",
            metric_value=opp["demandScore"],
            unit="score_0_100",
            source=source,
        ))

    if opp.get("growthRate") is not None:
        signals.append(MarketSignal(
            country=country,
            country_code=country_code,
            signal_type="export_trend",
            metric_name="cagr_growth_rate",
            metric_value=str(opp["growthRate"]),
            unit="percent",
            trend_direction="growing" if _parse_growth(opp["growthRate"]) > 0 else "declining",
            source=source,
        ))

    if opp.get("tariffRate") is not None:
        signals.append(MarketSignal(
            country=country,
            country_code=country_code,
            signal_type="import_trend",
            metric_name="tariff_rate",
            metric_value=str(opp["tariffRate"]),
            unit="percent",
            source=source,
        ))

    if opp.get("tradeValue") is not None:
        signals.append(MarketSignal(
            country=country,
            country_code=country_code,
            signal_type="import_trend",
            metric_name="trade_value",
            metric_value=opp["tradeValue"],
            unit="USD",
            source=source,
        ))

    return signals


def _parse_growth(val) -> float:
    """Parse a growth rate like '12.3%' or 12.3 to a float."""
    try:
        s = str(val).replace("%", "").strip()
        return float(s)
    except (ValueError, TypeError):
        return 0.0


# ── Public entry point ─────────────────────────────────────────────────────

async def run_market_intelligence(
    product_profile: ProductProfile,
    run_id: str = "",
) -> MarketIntelligenceOutput:
    """
    Gather macro market signals for the given product profile.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("market_intelligence", run_id)
    t0 = time.perf_counter()

    log.info(
        "Market intelligence started",
        product=product_profile.product_name,
        category=product_profile.category,
    )

    all_signals: list[MarketSignal] = []
    countries_analyzed: set[str] = set()
    errors: list[str] = []

    # 1. Fetch market opportunities from dataset
    try:
        opportunities = await _fetch_opportunities(
            product_profile.product_name,
            limit=settings.pipeline_top_countries,
        )
        for opp in opportunities:
            signals = _opportunity_to_signals(opp)
            all_signals.extend(signals)
            countries_analyzed.add(opp.get("country", "Unknown"))
        log.info("Opportunities fetched", count=len(opportunities))
    except Exception as exc:
        log.error("Failed to fetch opportunities", error=str(exc)[:200])
        errors.append(f"opportunities: {str(exc)[:100]}")

    # 2. Fetch top destinations for broader context
    try:
        destinations = await _fetch_destinations(limit=settings.pipeline_top_countries)
        for dest in destinations:
            country = dest.get("country", "Unknown")
            if country not in countries_analyzed:
                source = SourceAttribution(
                    source_name="GlobeX Internal Trade Dataset",
                    source_type="dataset",
                    query_used=f"top destinations",
                )
                if dest.get("tradeValue") is not None:
                    all_signals.append(MarketSignal(
                        country=country,
                        country_code=dest.get("countryCode") or dest.get("country_code"),
                        signal_type="export_trend",
                        metric_name="total_trade_value",
                        metric_value=dest["tradeValue"],
                        unit="USD",
                        source=source,
                    ))
                countries_analyzed.add(country)
        log.info("Destinations fetched", count=len(destinations))
    except Exception as exc:
        log.error("Failed to fetch destinations", error=str(exc)[:200])
        errors.append(f"destinations: {str(exc)[:100]}")

    # 3. Fetch dataset stats for coverage info
    data_coverage = None
    try:
        stats = await _fetch_dataset_stats()
        years = stats.get("yearsRange") or stats.get("years_range")
        records = stats.get("tradeFlowRecords") or stats.get("total_records")
        if years:
            data_coverage = f"{years} ({records or '?'} records)"
    except Exception:
        pass

    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "Market intelligence complete",
        signals=len(all_signals),
        countries=len(countries_analyzed),
        errors=len(errors),
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()

    return MarketIntelligenceOutput(
        product_profile=product_profile,
        signals=all_signals,
        countries_analyzed=sorted(countries_analyzed),
        data_coverage=data_coverage,
        errors=errors,
    )
