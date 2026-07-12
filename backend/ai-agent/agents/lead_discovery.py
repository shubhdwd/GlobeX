"""
GlobeX AI — Lead Discovery Agent
==================================
Finds candidate companies/buyers within top-scoring markets.

Responsibilities
----------------
* Search **multiple** trusted business sources (the internal trade
  dataset is the primary; the architecture supports adding external
  APIs later).
* **Deduplicate** companies across sources before handing off.
* **Normalise** company names (casing, legal suffixes, abbreviations)
  so the same entity isn't tracked twice.
* Extract **structured** business information — each contact field is
  its own column, not concatenated text.
* Assign a **per-field confidence score** — a lead can have a
  high-confidence website and a low-confidence email at the same time.

This agent does NOT verify leads — that is the Lead Verification
Agent's job.
"""
from __future__ import annotations

import re
import time
import uuid
from datetime import datetime

from resilience import SourceResult, execute_sources_parallel, resilient_http_get
from schemas import (
    DiscoveredLead,
    FieldWithConfidence,
    LeadDiscoveryOutput,
    ProductProfile,
    CountryScore,
    SourceAttribution,
)
from utils.config import get_settings
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)
settings = get_settings()


# ── Company-name normalisation ──────────────────────────────────────────────

# Common legal suffixes to strip for dedup matching
_LEGAL_SUFFIXES = re.compile(
    r"\b(inc|incorporated|corp|corporation|llc|ltd|limited|plc|gmbh|"
    r"ag|sa|sas|sarl|bv|nv|pty|pvt|co|company|group|holdings?|"
    r"enterprises?|international|intl)\b\.?",
    re.IGNORECASE,
)
_MULTI_SPACE = re.compile(r"\s+")


def normalise_company_name(name: str) -> str:
    """
    Produce a canonical form for dedup matching.

    Steps:
    1. Lower-case
    2. Strip legal suffixes (Inc, Ltd, GmbH …)
    3. Remove punctuation except alphanumeric + space
    4. Collapse whitespace
    5. Strip leading/trailing whitespace
    """
    n = name.lower()
    n = _LEGAL_SUFFIXES.sub("", n)
    n = re.sub(r"[^a-z0-9\s]", "", n)
    n = _MULTI_SPACE.sub(" ", n).strip()
    return n


# ── Internal trade-dataset source ───────────────────────────────────────────

async def _fetch_from_internal_dataset(
    country: str,
    product: str,
    limit: int,
) -> list[dict]:
    """Query the Node.js internal trade data API for trade partners."""
    result = await resilient_http_get(
        url=f"{settings.internal_api_url}/partners",
        params={"limit": limit, "country": country, "product": product},
        source_name="globex_internal_dataset",
        max_retries=settings.retry_max_attempts,
        base_delay=settings.retry_base_delay,
    )
    if result.success and result.data:
        data = result.data
        if isinstance(data, dict):
            return data.get("data", [])
        if isinstance(data, list):
            return data
    log.warning(
        "Internal dataset returned no partners",
        country=country,
        product=product,
        error=result.error,
    )
    return []


def _internal_record_to_lead(record: dict) -> DiscoveredLead:
    """Convert an internal dataset record to a DiscoveredLead."""
    company_name = record.get("companyName") or record.get("company_name") or record.get("country", "Unknown")

    # Build per-field confidence from what's available
    website_val = record.get("website")
    email_val = record.get("email")
    phone_val = record.get("phone")
    address_val = record.get("address")
    linkedin_val = record.get("linkedin")

    return DiscoveredLead(
        company_name=company_name,
        company_name_normalized=normalise_company_name(company_name),
        country=record.get("country", ""),
        country_code=record.get("countryCode") or record.get("country_code"),
        website=FieldWithConfidence(
            value=website_val,
            confidence=0.8 if website_val else 0.0,
            source="globex_dataset" if website_val else "missing",
        ),
        email=FieldWithConfidence(
            value=email_val,
            confidence=0.6 if email_val else 0.0,
            source="globex_dataset" if email_val else "missing",
        ),
        phone=FieldWithConfidence(
            value=phone_val,
            confidence=0.6 if phone_val else 0.0,
            source="globex_dataset" if phone_val else "missing",
        ),
        address=FieldWithConfidence(
            value=address_val,
            confidence=0.5 if address_val else 0.0,
            source="globex_dataset" if address_val else "missing",
        ),
        linkedin=FieldWithConfidence(
            value=linkedin_val,
            confidence=0.5 if linkedin_val else 0.0,
            source="globex_dataset" if linkedin_val else "missing",
        ),
        industry=record.get("industry"),
        import_volume=_safe_float(record.get("importVolume") or record.get("import_volume")),
        import_volume_unit="USD",
        sources=[
            SourceAttribution(
                source_name="GlobeX Internal Trade Dataset",
                source_type="dataset",
                query_used=f"country={record.get('country')}, product={record.get('industry', '')}",
            )
        ],
        overall_confidence=0.7,
    )


def _safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).replace(",", "").replace("$", ""))
    except (ValueError, TypeError):
        return None


# ── Deduplication ───────────────────────────────────────────────────────────

def _deduplicate_leads(leads: list[DiscoveredLead]) -> tuple[list[DiscoveredLead], int]:
    """
    Remove duplicates by normalised name + country.
    When duplicates are found, merge their sources and keep the one
    with the higher overall confidence.
    """
    seen: dict[str, DiscoveredLead] = {}
    dupes = 0

    for lead in leads:
        key = f"{lead.company_name_normalized}|{lead.country.lower()}"
        if key in seen:
            existing = seen[key]
            # Merge sources
            existing.sources.extend(lead.sources)
            # Keep higher confidence fields
            for field_name in ("website", "email", "phone", "address", "linkedin"):
                existing_field: FieldWithConfidence = getattr(existing, field_name)
                new_field: FieldWithConfidence = getattr(lead, field_name)
                if new_field.confidence > existing_field.confidence:
                    setattr(existing, field_name, new_field)
            if lead.overall_confidence > existing.overall_confidence:
                existing.overall_confidence = lead.overall_confidence
            dupes += 1
        else:
            seen[key] = lead

    return list(seen.values()), dupes


# ── Public entry point ──────────────────────────────────────────────────────

async def run_lead_discovery(
    product_profile: ProductProfile,
    top_countries: list[CountryScore],
    run_id: str = "",
    max_leads_per_country: int | None = None,
) -> LeadDiscoveryOutput:
    """
    Discover candidate companies/buyers in the top-scoring markets.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("lead_discovery", run_id)
    t0 = time.perf_counter()

    max_per_country = max_leads_per_country or settings.pipeline_max_leads
    all_leads: list[DiscoveredLead] = []
    sources_queried: list[str] = []
    sources_failed: list[str] = []
    errors: list[str] = []
    total_raw = 0

    log.info(
        "Lead discovery started",
        product=product_profile.product_name,
        countries=len(top_countries),
        max_per_country=max_per_country,
    )

    # Query each country in parallel
    import functools

    async def _query_country(cs: CountryScore) -> list[DiscoveredLead]:
        records = await _fetch_from_internal_dataset(
            country=cs.country,
            product=product_profile.product_name,
            limit=max_per_country,
        )
        return [_internal_record_to_lead(r) for r in records]

    source_fns = [
        (
            f"internal_dataset_{cs.country}",
            functools.partial(_query_country, cs),
        )
        for cs in top_countries
    ]

    results: list[SourceResult] = await execute_sources_parallel(source_fns)

    for result in results:
        sources_queried.append(result.source_name)
        if result.success and result.data:
            country_leads: list[DiscoveredLead] = result.data
            total_raw += len(country_leads)
            all_leads.extend(country_leads)
        else:
            sources_failed.append(result.source_name)
            if result.error:
                errors.append(f"{result.source_name}: {result.error}")

    # Deduplicate across all sources / countries
    deduped, dupes_removed = _deduplicate_leads(all_leads)

    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "Lead discovery complete",
        total_raw=total_raw,
        after_dedup=len(deduped),
        duplicates_removed=dupes_removed,
        sources_ok=len(sources_queried) - len(sources_failed),
        sources_failed=len(sources_failed),
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()

    return LeadDiscoveryOutput(
        leads=deduped,
        sources_queried=sources_queried,
        sources_failed=sources_failed,
        duplicates_removed=dupes_removed,
        total_raw_results=total_raw,
        errors=errors,
    )
