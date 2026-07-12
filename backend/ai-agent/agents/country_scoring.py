"""
GlobeX AI — Country Opportunity Scoring Agent
===============================================
Scores and ranks candidate countries/markets by opportunity fit using
explicit, inspectable criteria — no opaque LLM score.

Scoring dimensions (all data-driven from the Market Intelligence signals):
1. trade_volume — total bilateral trade value
2. growth_rate — CAGR / trend growth
3. tariff_friendliness — lower tariff → higher score
4. demand_indicator — dataset demand score
5. trade_agreement_bonus — FTA/CEPA presence

No LLM is involved — this is pure numeric scoring from dataset signals.
"""
from __future__ import annotations

import time
import uuid

from schemas import (
    CountryScore,
    CountryScoringOutput,
    MarketIntelligenceOutput,
    MarketSignal,
    ProductProfile,
    ScoreDimension,
)
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)


# ── Scoring weights (sum to 1.0) ───────────────────────────────────────────

DIMENSION_WEIGHTS: dict[str, float] = {
    "trade_volume": 0.30,
    "growth_rate": 0.25,
    "tariff_friendliness": 0.15,
    "demand_indicator": 0.20,
    "trade_agreement_bonus": 0.10,
}

METHODOLOGY = (
    "Countries are scored on 5 dimensions derived exclusively from the "
    "GlobeX trade dataset: trade_volume (30%), growth_rate (25%), "
    "demand_indicator (20%), tariff_friendliness (15%), "
    "trade_agreement_bonus (10%). Each dimension is normalised to 0-100 "
    "and weighted. No LLM-generated scores are used."
)


# ── Signal aggregation per country ─────────────────────────────────────────

def _aggregate_signals_by_country(
    signals: list[MarketSignal],
) -> dict[str, dict[str, float | str]]:
    """
    Group market signals by country and extract the best value per metric.
    Returns {country: {metric_name: value, ...}}
    """
    per_country: dict[str, dict[str, float | str]] = {}

    for sig in signals:
        country = sig.country
        if country not in per_country:
            per_country[country] = {"country_code": sig.country_code or ""}

        metric = sig.metric_name
        val = sig.metric_value

        # Try to parse numeric value
        numeric = _to_float(val)
        if numeric is not None:
            existing = per_country[country].get(metric)
            if existing is None or (isinstance(existing, (int, float)) and numeric > existing):
                per_country[country][metric] = numeric
        elif metric not in per_country[country]:
            per_country[country][metric] = val

    return per_country


def _to_float(val) -> float | None:
    if val is None:
        return None
    try:
        s = str(val).replace("%", "").replace(",", "").replace("$", "").strip()
        return float(s)
    except (ValueError, TypeError):
        return None


# ── Per-dimension scoring ──────────────────────────────────────────────────

def _score_trade_volume(metrics: dict, all_volumes: list[float]) -> ScoreDimension:
    """Normalise trade volume relative to the max across all countries."""
    raw = _to_float(metrics.get("trade_value") or metrics.get("total_trade_value", 0))
    if raw is None or raw <= 0:
        raw = 0.0

    max_vol = max(all_volumes) if all_volumes else 1.0
    normalised = (raw / max_vol * 100) if max_vol > 0 else 0

    weight = DIMENSION_WEIGHTS["trade_volume"]
    return ScoreDimension(
        dimension="trade_volume",
        raw_value=raw,
        normalized_score=min(normalised, 100.0),
        weight=weight,
        weighted_score=min(normalised, 100.0) * weight,
        source="dataset",
    )


def _score_growth_rate(metrics: dict, all_growth: list[float]) -> ScoreDimension:
    """Normalise CAGR growth rate. Positive growth → higher score."""
    raw = _to_float(metrics.get("cagr_growth_rate", 0))
    if raw is None:
        raw = 0.0

    # Map growth rate to 0-100: -10% → 0, 0% → 40, +20% → 80, +40%+ → 100
    if raw <= -10:
        normalised = 0.0
    elif raw <= 0:
        normalised = 40.0 * (1 + raw / 10)
    elif raw <= 20:
        normalised = 40.0 + (raw / 20) * 40.0
    else:
        normalised = min(80.0 + (raw - 20) / 20 * 20, 100.0)

    weight = DIMENSION_WEIGHTS["growth_rate"]
    return ScoreDimension(
        dimension="growth_rate",
        raw_value=raw,
        normalized_score=normalised,
        weight=weight,
        weighted_score=normalised * weight,
        source="dataset",
    )


def _score_tariff_friendliness(metrics: dict) -> ScoreDimension:
    """Lower tariff → higher score. 0% → 100, 50%+ → 0."""
    raw = _to_float(metrics.get("tariff_rate", 10))
    if raw is None:
        raw = 10.0

    # Invert: lower tariff = better
    normalised = max(100 - raw * 2, 0.0)

    weight = DIMENSION_WEIGHTS["tariff_friendliness"]
    return ScoreDimension(
        dimension="tariff_friendliness",
        raw_value=raw,
        normalized_score=normalised,
        weight=weight,
        weighted_score=normalised * weight,
        source="dataset",
    )


def _score_demand_indicator(metrics: dict) -> ScoreDimension:
    """Direct pass-through of dataset demand score (already 0-100)."""
    raw = _to_float(metrics.get("demand_score", 0))
    if raw is None:
        raw = 0.0

    normalised = min(raw, 100.0)

    weight = DIMENSION_WEIGHTS["demand_indicator"]
    return ScoreDimension(
        dimension="demand_indicator",
        raw_value=raw,
        normalized_score=normalised,
        weight=weight,
        weighted_score=normalised * weight,
        source="dataset",
    )


def _score_trade_agreement(metrics: dict) -> ScoreDimension:
    """Bonus score if trade agreements exist. Binary for now."""
    # The dataset doesn't have explicit FTA data, so this is a placeholder
    # that can be enriched with RAG-sourced trade agreement data later
    has_agreement = bool(metrics.get("trade_agreement"))
    normalised = 70.0 if has_agreement else 30.0  # Baseline of 30 since most countries have some arrangement

    weight = DIMENSION_WEIGHTS["trade_agreement_bonus"]
    return ScoreDimension(
        dimension="trade_agreement_bonus",
        raw_value="yes" if has_agreement else "no",
        normalized_score=normalised,
        weight=weight,
        weighted_score=normalised * weight,
        source="dataset",
    )


# ── Public entry point ─────────────────────────────────────────────────────

async def run_country_scoring(
    product_profile: ProductProfile,
    market_intelligence: MarketIntelligenceOutput,
    run_id: str = "",
) -> CountryScoringOutput:
    """
    Score and rank countries by export opportunity.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("country_scoring", run_id)
    t0 = time.perf_counter()

    log.info(
        "Country scoring started",
        product=product_profile.product_name,
        signals=len(market_intelligence.signals),
        countries=len(market_intelligence.countries_analyzed),
    )

    errors: list[str] = []

    # Aggregate signals by country
    per_country = _aggregate_signals_by_country(market_intelligence.signals)

    if not per_country:
        log.warning("No signals to score — returning empty result")
        clear_agent_context()
        return CountryScoringOutput(
            product_profile=product_profile,
            scored_countries=[],
            scoring_methodology=METHODOLOGY,
            errors=["No market signals available for scoring"],
        )

    # Pre-compute normalisation ranges
    all_volumes = [
        _to_float(m.get("trade_value") or m.get("total_trade_value", 0)) or 0.0
        for m in per_country.values()
    ]
    all_growth = [
        _to_float(m.get("cagr_growth_rate", 0)) or 0.0
        for m in per_country.values()
    ]

    # Score each country
    scored: list[CountryScore] = []
    for country, metrics in per_country.items():
        try:
            dimensions = [
                _score_trade_volume(metrics, all_volumes),
                _score_growth_rate(metrics, all_growth),
                _score_tariff_friendliness(metrics),
                _score_demand_indicator(metrics),
                _score_trade_agreement(metrics),
            ]

            composite = sum(d.weighted_score for d in dimensions)
            composite = min(composite, 100.0)

            scored.append(CountryScore(
                country=country,
                country_code=str(metrics.get("country_code", "")) or None,
                composite_score=composite,
                dimensions=dimensions,
            ))
        except Exception as exc:
            log.error("Country scoring error", country=country, error=str(exc)[:200])
            errors.append(f"{country}: {str(exc)[:100]}")

    # Sort and assign ranks
    scored.sort(key=lambda c: c.composite_score, reverse=True)
    for i, cs in enumerate(scored, 1):
        cs.rank = i
        cs.recommendation = (
            "Strong opportunity" if cs.composite_score >= 60
            else "Moderate opportunity" if cs.composite_score >= 40
            else "Lower priority"
        )

    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "Country scoring complete",
        scored=len(scored),
        top_country=scored[0].country if scored else "none",
        top_score=scored[0].composite_score if scored else 0,
        duration_ms=round(elapsed, 1),
    )

    # Log top 5 with breakdown
    for cs in scored[:5]:
        dim_summary = ", ".join(f"{d.dimension}={d.normalized_score:.0f}" for d in cs.dimensions)
        log.info(
            "Top country",
            rank=cs.rank,
            country=cs.country,
            score=f"{cs.composite_score:.1f}",
            dimensions=dim_summary,
        )

    clear_agent_context()

    return CountryScoringOutput(
        product_profile=product_profile,
        scored_countries=scored,
        scoring_methodology=METHODOLOGY,
        errors=errors,
    )
