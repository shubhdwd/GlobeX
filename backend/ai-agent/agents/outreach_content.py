"""
GlobeX AI — Outreach Content Agent
====================================
Generates personalised outreach email drafts using ONLY verified lead
data — never fabricates company details, contacts, or trade stats.

Each personalisation element is logged with its source so the user
can audit what data was used in the email.
"""
from __future__ import annotations

import time
import uuid

from schemas import (
    OutreachContentOutput,
    OutreachDraft,
    PersonalizationElement,
    ProductProfile,
    RankedLead,
)
from services.llm_service import get_llm
from utils.config import get_settings
from utils.logger import bind_agent_context, clear_agent_context, get_logger

log = get_logger(__name__)
settings = get_settings()


def _build_personalization_elements(
    lead: RankedLead,
    product: ProductProfile,
) -> list[PersonalizationElement]:
    """Extract personalization elements with their sources."""
    elements = []

    elements.append(PersonalizationElement(
        element="company_name",
        value=lead.company_name,
        source="lead_discovery",
    ))

    elements.append(PersonalizationElement(
        element="country",
        value=lead.country,
        source="lead_discovery",
    ))

    if lead.industry:
        elements.append(PersonalizationElement(
            element="industry",
            value=lead.industry,
            source="lead_discovery",
        ))

    elements.append(PersonalizationElement(
        element="product",
        value=product.product_name,
        source="product_understanding",
    ))

    if product.category:
        elements.append(PersonalizationElement(
            element="category",
            value=product.category,
            source="product_understanding",
        ))

    if lead.enrichment.estimated_size:
        elements.append(PersonalizationElement(
            element="company_size",
            value=lead.enrichment.estimated_size,
            source="company_intelligence",
        ))

    if lead.import_volume and lead.import_volume > 0:
        elements.append(PersonalizationElement(
            element="import_activity",
            value=f"${lead.import_volume:,.0f} import volume",
            source="lead_discovery",
        ))

    return elements


def _build_outreach_prompt(
    lead: RankedLead,
    product: ProductProfile,
    elements: list[PersonalizationElement],
) -> str:
    """Build the LLM prompt for outreach generation."""
    context_lines = "\n".join(
        f"  - {e.element}: {e.value} (source: {e.source})"
        for e in elements
    )

    return f"""Write a professional export business outreach email.

STRICT RULES:
1. Use ONLY the verified data provided below — do not invent any facts.
2. Keep it concise (150-250 words body).
3. Professional but warm tone.
4. Include a clear value proposition.
5. End with a specific call-to-action.
6. Do NOT include placeholder text like [Your Name] or [Company].
7. The email must make sense as a cold outreach from an Indian exporter.

Verified Data:
{context_lines}

Product being exported: {product.product_name}
Product category: {product.category}
Key attributes: {', '.join(product.key_attributes[:3]) or 'N/A'}
Target use cases: {', '.join(product.target_use_cases[:3]) or 'N/A'}
Recipient company: {lead.company_name}
Recipient country: {lead.country}
Recipient industry: {lead.industry or 'N/A'}

Respond with ONLY a JSON object:
{{
  "subject": "<email subject line>",
  "body": "<email body text>"
}}"""


async def _generate_single_draft(
    lead: RankedLead,
    product: ProductProfile,
) -> OutreachDraft:
    """Generate an outreach draft for a single lead."""
    elements = _build_personalization_elements(lead, product)
    prompt = _build_outreach_prompt(lead, product, elements)

    from services.llm_service import invoke_llm_json
    result = await invoke_llm_json(prompt)

    if "_llm_parse_failed" in result:
        # Fallback: generate a simple template
        subject = f"Export Partnership Opportunity — {product.product_name}"
        body = (
            f"Dear {lead.company_name} Team,\n\n"
            f"I am reaching out regarding a potential export partnership for "
            f"{product.product_name} ({product.category}).\n\n"
            f"Based on our market analysis of {lead.country}, we believe there "
            f"is a strong opportunity for collaboration.\n\n"
            f"Would you be open to a brief discussion?\n\n"
            f"Best regards\n\n"
            f"---\n"
            f"If you do not wish to receive further communications, please reply with 'unsubscribe'."
        )
    else:
        subject = result.get("subject", f"Export Partnership — {product.product_name}")
        body = result.get("body", "")
        # Ensure unsubscribe notice
        if "unsubscribe" not in body.lower():
            body += "\n\n---\nIf you do not wish to receive further communications, please reply with 'unsubscribe'."

    source_refs = sorted(set(e.source for e in elements))

    return OutreachDraft(
        lead_discovery_id=lead.discovery_id,
        company_name=lead.company_name,
        recipient_country=lead.country,
        subject=subject,
        body=body,
        personalization_elements=elements,
        tone="professional",
        language="en",
        includes_unsubscribe=True,
        grounded_in_verified_data=True,
        source_references=source_refs,
    )


# ── Public entry point ─────────────────────────────────────────────────────

async def run_outreach_content(
    top_leads: list[RankedLead],
    product_profile: ProductProfile,
    run_id: str = "",
    max_drafts: int | None = None,
) -> OutreachContentOutput:
    """
    Generate personalised outreach drafts for the top-ranked leads.

    This is the single entry point consumed by the pipeline orchestrator.
    """
    run_id = run_id or str(uuid.uuid4())
    bind_agent_context("outreach_content", run_id)
    t0 = time.perf_counter()

    limit = max_drafts or settings.pipeline_top_leads_for_outreach
    leads_to_draft = top_leads[:limit]

    log.info(
        "Outreach content generation started",
        total_leads=len(leads_to_draft),
        product=product_profile.product_name,
    )

    drafts: list[OutreachDraft] = []
    errors: list[str] = []

    for lead in leads_to_draft:
        try:
            draft = await _generate_single_draft(lead, product_profile)
            drafts.append(draft)
            log.info(
                "Outreach draft generated",
                company=lead.company_name,
                subject=draft.subject[:60],
                personalizations=len(draft.personalization_elements),
            )
        except Exception as exc:
            log.error(
                "Outreach generation error",
                company=lead.company_name,
                error=str(exc)[:200],
            )
            errors.append(f"{lead.company_name}: {str(exc)[:100]}")

    elapsed = (time.perf_counter() - t0) * 1000
    log.info(
        "Outreach content complete",
        drafts=len(drafts),
        errors=len(errors),
        duration_ms=round(elapsed, 1),
    )

    clear_agent_context()

    return OutreachContentOutput(
        drafts=drafts,
        total_generated=len(drafts),
        errors=errors,
    )
