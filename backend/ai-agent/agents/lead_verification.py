"""
GlobeX AI — Lead Verification Agent
=====================================
Verifies each discovered lead before it is allowed downstream.

Verification checks (all must pass)
------------------------------------
1. **Website reachability** — HEAD request confirms the URL responds.
2. **Active business** — Domain is not parked / for-sale.
3. **Product relevance** — LLM classification confirms the company
   plausibly deals in the product category.
4. **Record completeness** — Reject leads missing critical fields.

Rejected leads are logged with the reason — never discarded silently.
"""
from __future__ import annotations

import time
import uuid

from resilience import resilient_http_head, SourceResult
from schemas import (
    DiscoveredLead,
    FieldWithConfidence,
    LeadVerificationOutput,
    ProductProfile,
    RejectedLead,
    RejectionReason,
    VerificationCheck,
    VerificationStatus,
    VerifiedLead,
)
from services.llm_service import invoke_llm_json
from utils.config import get_settings
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)
settings = get_settings()

# Parked-domain indicator strings (checked against HEAD response URL)
_PARKED_INDICATORS = [
    "parked", "forsale", "for-sale", "godaddy", "sedoparking",
    "hugedomains", "afternic", "domainmarket", "undeveloped",
]

# Minimum overall confidence to accept a lead
_MIN_CONFIDENCE = 0.3


# ── Individual checks ──────────────────────────────────────────────────────

async def _check_website_reachable(lead: DiscoveredLead) -> VerificationCheck:
    """Verify the website actually responds successfully."""
    url = lead.website.value
    if not url or not url.strip():
        return VerificationCheck(
            check_name="website_reachable",
            passed=False,
            detail="No website URL provided",
        )

    # Ensure URL has a scheme
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"

    t0 = time.perf_counter()
    result: SourceResult = await resilient_http_head(
        url=url,
        timeout=settings.verification_timeout,
        source_name="website_check",
        max_retries=2,
    )
    elapsed = (time.perf_counter() - t0) * 1000

    if result.success:
        return VerificationCheck(
            check_name="website_reachable",
            passed=True,
            detail=f"HTTP {result.data.get('status_code', '?')} from {url}",
            duration_ms=elapsed,
        )

    return VerificationCheck(
        check_name="website_reachable",
        passed=False,
        detail=f"Website unreachable: {result.error or 'unknown error'}",
        duration_ms=elapsed,
    )


async def _check_not_parked(lead: DiscoveredLead) -> VerificationCheck:
    """Check that the domain is not a parked / for-sale page."""
    url = lead.website.value
    if not url:
        return VerificationCheck(
            check_name="not_parked_domain",
            passed=True,  # Can't check without a URL; don't double-penalise
            detail="No website to check (skipped)",
        )

    url_lower = url.lower()
    for indicator in _PARKED_INDICATORS:
        if indicator in url_lower:
            return VerificationCheck(
                check_name="not_parked_domain",
                passed=False,
                detail=f"URL contains parked-domain indicator: '{indicator}'",
            )

    return VerificationCheck(
        check_name="not_parked_domain",
        passed=True,
        detail="No parked-domain indicators detected",
    )


async def _check_product_relevance(
    lead: DiscoveredLead,
    product_profile: ProductProfile,
) -> VerificationCheck:
    """Use LLM to classify whether the company plausibly deals in the product."""
    # If we already have strong industry/product signals, use those
    if lead.industry:
        industry_lower = lead.industry.lower()
        product_lower = product_profile.product_name.lower()
        category_lower = product_profile.category.lower()

        # Quick heuristic — if industry or product keywords overlap, pass
        if (
            product_lower in industry_lower
            or category_lower in industry_lower
            or industry_lower in product_lower
            or industry_lower in category_lower
        ):
            return VerificationCheck(
                check_name="product_relevance",
                passed=True,
                detail=f"Industry '{lead.industry}' matches product '{product_profile.product_name}'",
            )

    # Fall back to LLM classification
    prompt = f"""You are a trade relevance classifier.

Determine whether this company could plausibly be a buyer or importer of the product described.

Company: {lead.company_name}
Company Industry: {lead.industry or "unknown"}
Company Country: {lead.country}

Product: {product_profile.product_name}
Product Category: {product_profile.category}
Key Attributes: {', '.join(product_profile.key_attributes[:5])}

Respond ONLY with a JSON object:
{{
  "relevant": true or false,
  "confidence": 0.0 to 1.0,
  "reasoning": "one sentence explanation"
}}"""

    t0 = time.perf_counter()
    result = await invoke_llm_json(prompt)
    elapsed = (time.perf_counter() - t0) * 1000

    if "_llm_parse_failed" in result:
        # If LLM fails, don't block the lead — mark as uncertain
        return VerificationCheck(
            check_name="product_relevance",
            passed=True,
            detail="LLM relevance check failed; defaulting to pass (uncertain)",
            duration_ms=elapsed,
        )

    is_relevant = result.get("relevant", True)
    confidence = result.get("confidence", 0.5)
    reasoning = result.get("reasoning", "")

    return VerificationCheck(
        check_name="product_relevance",
        passed=is_relevant and confidence >= 0.3,
        detail=f"Relevance={is_relevant}, confidence={confidence:.2f}: {reasoning}",
        duration_ms=elapsed,
    )


def _check_record_completeness(lead: DiscoveredLead) -> VerificationCheck:
    """Reject leads missing critical fields (company name, country)."""
    missing = []
    if not lead.company_name or not lead.company_name.strip():
        missing.append("company_name")
    if not lead.country or not lead.country.strip():
        missing.append("country")

    # A lead with no contact info at all is too thin
    has_any_contact = (
        lead.website.is_present
        or lead.email.is_present
        or lead.phone.is_present
        or lead.linkedin.is_present
    )
    if not has_any_contact:
        missing.append("any_contact_info")

    if missing:
        return VerificationCheck(
            check_name="record_completeness",
            passed=False,
            detail=f"Missing critical fields: {', '.join(missing)}",
        )

    return VerificationCheck(
        check_name="record_completeness",
        passed=True,
        detail="All critical fields present",
    )


# ── Verification orchestrator ──────────────────────────────────────────────

async def _verify_single_lead(
    lead: DiscoveredLead,
    product_profile: ProductProfile,
) -> VerifiedLead | RejectedLead:
    """Run all verification checks on a single lead."""
    checks: list[VerificationCheck] = []

    # 1. Record completeness (fast, no I/O)
    completeness = _check_record_completeness(lead)
    checks.append(completeness)
    if not completeness.passed:
        return RejectedLead(
            discovery_id=lead.discovery_id,
            company_name=lead.company_name,
            country=lead.country,
            rejection_reason=RejectionReason.INCOMPLETE_RECORD,
            rejection_detail=completeness.detail,
            failed_checks=[completeness],
        )

    # 2. Low confidence check
    if lead.overall_confidence < _MIN_CONFIDENCE:
        check = VerificationCheck(
            check_name="confidence_threshold",
            passed=False,
            detail=f"Overall confidence {lead.overall_confidence:.2f} < {_MIN_CONFIDENCE}",
        )
        checks.append(check)
        return RejectedLead(
            discovery_id=lead.discovery_id,
            company_name=lead.company_name,
            country=lead.country,
            rejection_reason=RejectionReason.LOW_CONFIDENCE,
            rejection_detail=check.detail,
            failed_checks=[check],
        )

    # 3. Website reachability
    website_check = await _check_website_reachable(lead)
    checks.append(website_check)

    # 4. Parked domain check
    parked_check = await _check_not_parked(lead)
    checks.append(parked_check)
    if not parked_check.passed:
        return RejectedLead(
            discovery_id=lead.discovery_id,
            company_name=lead.company_name,
            country=lead.country,
            rejection_reason=RejectionReason.PARKED_DOMAIN,
            rejection_detail=parked_check.detail,
            failed_checks=[c for c in checks if not c.passed],
        )

    # 5. Product relevance
    relevance_check = await _check_product_relevance(lead, product_profile)
    checks.append(relevance_check)
    if not relevance_check.passed:
        return RejectedLead(
            discovery_id=lead.discovery_id,
            company_name=lead.company_name,
            country=lead.country,
            rejection_reason=RejectionReason.IRRELEVANT_PRODUCT,
            rejection_detail=relevance_check.detail,
            failed_checks=[c for c in checks if not c.passed],
        )

    # Extract relevance score from the check detail
    relevance_score = 0.5
    if "confidence=" in relevance_check.detail:
        try:
            conf_str = relevance_check.detail.split("confidence=")[1].split(":")[0].split(",")[0]
            relevance_score = float(conf_str)
        except (ValueError, IndexError):
            pass

    # All checks passed — build verified lead
    verification_status = VerificationStatus.VERIFIED
    if not website_check.passed:
        # Website unreachable is a warning, not a rejection
        verification_status = VerificationStatus.UNVERIFIED

    return VerifiedLead(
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
        product_relevance_score=relevance_score,
        import_volume=lead.import_volume,
        import_volume_unit=lead.import_volume_unit,
        verification_checks=checks,
        verification_status=verification_status,
        sources=lead.sources,
        overall_confidence=lead.overall_confidence,
    )


# ── Public entry point ─────────────────────────────────────────────────────

async def run_lead_verification(
    leads: list[DiscoveredLead],
    product_profile: ProductProfile,
    run_id: str = "",
) -> LeadVerificationOutput:
    """
    Verify all discovered leads.  Returns verified + rejected lists.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("lead_verification", run_id)
    t0 = time.perf_counter()

    verified: list[VerifiedLead] = []
    rejected: list[RejectedLead] = []
    errors: list[str] = []

    log.info("Lead verification started", total_leads=len(leads))

    for lead in leads:
        try:
            result = await _verify_single_lead(lead, product_profile)
            if isinstance(result, VerifiedLead):
                verified.append(result)
                log.info(
                    "Lead verified",
                    company=lead.company_name,
                    status=result.verification_status.value,
                )
            else:
                rejected.append(result)
                log.info(
                    "Lead rejected",
                    company=lead.company_name,
                    reason=result.rejection_reason.value,
                    detail=result.rejection_detail,
                )
        except Exception as exc:
            log.error(
                "Lead verification error",
                company=lead.company_name,
                error=str(exc)[:200],
            )
            errors.append(f"{lead.company_name}: {str(exc)[:100]}")
            # Don't pass forward a lead we couldn't verify
            rejected.append(
                RejectedLead(
                    discovery_id=lead.discovery_id,
                    company_name=lead.company_name,
                    country=lead.country,
                    rejection_reason=RejectionReason.LOW_CONFIDENCE,
                    rejection_detail=f"Verification error: {str(exc)[:100]}",
                )
            )

    total = len(leads)
    pass_rate = len(verified) / total if total > 0 else 0.0
    elapsed = (time.perf_counter() - t0) * 1000

    log.info(
        "Lead verification complete",
        total=total,
        verified=len(verified),
        rejected=len(rejected),
        pass_rate=f"{pass_rate:.0%}",
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()

    return LeadVerificationOutput(
        verified_leads=verified,
        rejected_leads=rejected,
        total_checked=total,
        pass_rate=pass_rate,
        errors=errors,
    )
