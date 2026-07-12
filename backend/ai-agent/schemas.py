"""
GlobeX AI — Inter-Agent Handoff Schemas
========================================
Every agent in the export intelligence pipeline communicates through
these Pydantic models.  Each handoff is schema-validated before the
next stage accepts it — no raw dicts cross agent boundaries.

Design decisions
----------------
* Per-field confidence (``FieldWithConfidence``) is a first-class
  concept so a lead can have high-confidence website and low-confidence
  email simultaneously.
* Every factual field carries a ``source`` tag (dataset name, tool name,
  or ``"ai_estimated"``) so downstream agents and the final report can
  cite provenance.
* ``"unverified"`` is an explicit sentinel — agents must never fill a
  field with a plausible guess; they leave it ``None`` and set
  ``confidence=0.0, source="missing"``.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Enums ────────────────────────────────────────────────────────────────────

class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    FAILED = "failed"
    SKIPPED = "skipped"


class RejectionReason(str, Enum):
    WEBSITE_UNREACHABLE = "website_unreachable"
    PARKED_DOMAIN = "parked_domain"
    NO_ACTIVITY_SIGNAL = "no_activity_signal"
    IRRELEVANT_PRODUCT = "irrelevant_product"
    INCOMPLETE_RECORD = "incomplete_record"
    LOW_CONFIDENCE = "low_confidence"
    DUPLICATE = "duplicate"


class LogLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


# ── Building blocks ─────────────────────────────────────────────────────────

class FieldWithConfidence(BaseModel):
    """A single data field with provenance and confidence."""
    value: str | None = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: str = "missing"

    @property
    def is_present(self) -> bool:
        return self.value is not None and self.value.strip() != ""


class SourceAttribution(BaseModel):
    """Tracks where a piece of data came from."""
    source_name: str
    source_type: str = "dataset"  # dataset | api | ai_estimated | rag | manual
    query_used: str | None = None
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)


# ── 1. Product Understanding Agent ──────────────────────────────────────────

class HSCodeCandidate(BaseModel):
    code: str
    description: str
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: str = "ai_estimated"


class ProductProfile(BaseModel):
    """Output of the Product Understanding Agent."""
    product_name: str
    category: str
    subcategory: str | None = None
    hs_code_candidates: list[HSCodeCandidate] = Field(default_factory=list)
    key_attributes: list[str] = Field(default_factory=list)
    target_use_cases: list[str] = Field(default_factory=list)
    target_regions: list[str] = Field(default_factory=list)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: SourceAttribution | None = None

    @field_validator("product_name")
    @classmethod
    def product_name_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("product_name must not be empty")
        return v.strip()


# ── 2. Market Intelligence Agent ────────────────────────────────────────────

class MarketSignal(BaseModel):
    """One market signal for a specific country/region."""
    country: str
    country_code: str | None = None
    signal_type: str  # import_trend | export_trend | demand_indicator | trade_agreement
    metric_name: str
    metric_value: float | str
    unit: str | None = None
    year_or_period: str | None = None
    trend_direction: str | None = None  # growing | declining | stable
    source: SourceAttribution


class MarketIntelligenceOutput(BaseModel):
    """Output of the Market Intelligence Agent."""
    product_profile: ProductProfile
    signals: list[MarketSignal] = Field(default_factory=list)
    countries_analyzed: list[str] = Field(default_factory=list)
    data_coverage: str | None = None  # e.g. "1988-2021"
    errors: list[str] = Field(default_factory=list)


# ── 3. Country Opportunity Scoring Agent ────────────────────────────────────

class ScoreDimension(BaseModel):
    """One axis of the country scoring rubric."""
    dimension: str
    raw_value: float | str
    normalized_score: float = Field(0.0, ge=0.0, le=100.0)
    weight: float = Field(0.0, ge=0.0, le=1.0)
    weighted_score: float = 0.0
    source: str = "dataset"


class CountryScore(BaseModel):
    """Scored and ranked country opportunity."""
    country: str
    country_code: str | None = None
    composite_score: float = Field(0.0, ge=0.0, le=100.0)
    rank: int = 0
    dimensions: list[ScoreDimension] = Field(default_factory=list)
    recommendation: str | None = None


class CountryScoringOutput(BaseModel):
    """Output of the Country Opportunity Scoring Agent."""
    product_profile: ProductProfile
    scored_countries: list[CountryScore] = Field(default_factory=list)
    scoring_methodology: str = ""
    errors: list[str] = Field(default_factory=list)


# ── 4. Lead Discovery Agent ────────────────────────────────────────────────

class DiscoveredLead(BaseModel):
    """A raw lead discovered from one or more sources, before verification."""
    discovery_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    company_name: str
    company_name_normalized: str = ""
    country: str
    country_code: str | None = None
    website: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    email: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    phone: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    address: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    linkedin: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    industry: str | None = None
    product_relevance_hint: str | None = None
    import_volume: float | None = None
    import_volume_unit: str | None = None
    sources: list[SourceAttribution] = Field(default_factory=list)
    overall_confidence: float = Field(0.0, ge=0.0, le=1.0)

    @field_validator("company_name")
    @classmethod
    def name_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("company_name must not be empty")
        return v.strip()


class LeadDiscoveryOutput(BaseModel):
    """Output of the Lead Discovery Agent."""
    leads: list[DiscoveredLead] = Field(default_factory=list)
    sources_queried: list[str] = Field(default_factory=list)
    sources_failed: list[str] = Field(default_factory=list)
    duplicates_removed: int = 0
    total_raw_results: int = 0
    errors: list[str] = Field(default_factory=list)


# ── 5. Lead Verification Agent ─────────────────────────────────────────────

class VerificationCheck(BaseModel):
    """Result of a single verification check on a lead."""
    check_name: str
    passed: bool
    detail: str = ""
    duration_ms: float = 0.0


class VerifiedLead(BaseModel):
    """A lead that has passed all verification checks."""
    discovery_id: str
    company_name: str
    company_name_normalized: str
    country: str
    country_code: str | None = None
    website: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    email: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    phone: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    address: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    linkedin: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    industry: str | None = None
    product_relevance_score: float = Field(0.0, ge=0.0, le=1.0)
    import_volume: float | None = None
    import_volume_unit: str | None = None
    verification_checks: list[VerificationCheck] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.VERIFIED
    sources: list[SourceAttribution] = Field(default_factory=list)
    overall_confidence: float = Field(0.0, ge=0.0, le=1.0)


class RejectedLead(BaseModel):
    """A lead that was rejected during verification."""
    discovery_id: str
    company_name: str
    country: str
    rejection_reason: RejectionReason
    rejection_detail: str
    failed_checks: list[VerificationCheck] = Field(default_factory=list)


class LeadVerificationOutput(BaseModel):
    """Output of the Lead Verification Agent."""
    verified_leads: list[VerifiedLead] = Field(default_factory=list)
    rejected_leads: list[RejectedLead] = Field(default_factory=list)
    total_checked: int = 0
    pass_rate: float = 0.0
    errors: list[str] = Field(default_factory=list)


# ── 6. Company Intelligence Agent ──────────────────────────────────────────

class CompanyEnrichment(BaseModel):
    """Extra intelligence gathered about a company."""
    estimated_size: str | None = None  # micro | small | medium | large
    employee_count_range: str | None = None
    annual_revenue_range: str | None = None
    years_active: int | None = None
    import_history_summary: str | None = None
    activity_signals: list[str] = Field(default_factory=list)
    relevant_certifications: list[str] = Field(default_factory=list)
    enrichment_source: str = "dataset"


class EnrichedLead(BaseModel):
    """A verified lead enriched with deeper company data."""
    # Carry forward all verified lead data
    discovery_id: str
    company_name: str
    company_name_normalized: str
    country: str
    country_code: str | None = None
    website: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    email: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    phone: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    address: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    linkedin: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    industry: str | None = None
    product_relevance_score: float = Field(0.0, ge=0.0, le=1.0)
    import_volume: float | None = None
    import_volume_unit: str | None = None
    verification_status: VerificationStatus = VerificationStatus.VERIFIED
    sources: list[SourceAttribution] = Field(default_factory=list)
    overall_confidence: float = Field(0.0, ge=0.0, le=1.0)
    # Enrichment fields
    enrichment: CompanyEnrichment = Field(default_factory=CompanyEnrichment)


class CompanyIntelligenceOutput(BaseModel):
    """Output of the Company Intelligence Agent."""
    enriched_leads: list[EnrichedLead] = Field(default_factory=list)
    enrichment_rate: float = 0.0  # fraction of leads that got new data
    errors: list[str] = Field(default_factory=list)


# ── 7. Lead Ranking Agent ──────────────────────────────────────────────────

class LeadSubScore(BaseModel):
    """One dimension of the lead quality rubric."""
    dimension: str  # product_relevance | import_activity | company_size | contact_completeness | website_quality | geographic_fit
    score: float = Field(0.0, ge=0.0, le=100.0)
    weight: float = Field(0.0, ge=0.0, le=1.0)
    weighted_score: float = 0.0
    reasoning: str = ""


class RankedLead(BaseModel):
    """A fully scored and ranked lead."""
    rank: int
    discovery_id: str
    company_name: str
    company_name_normalized: str
    country: str
    country_code: str | None = None
    website: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    email: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    phone: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    address: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    linkedin: FieldWithConfidence = Field(default_factory=FieldWithConfidence)
    industry: str | None = None
    import_volume: float | None = None
    enrichment: CompanyEnrichment = Field(default_factory=CompanyEnrichment)
    # Scoring
    sub_scores: list[LeadSubScore] = Field(default_factory=list)
    composite_score: float = Field(0.0, ge=0.0, le=100.0)
    overall_confidence: float = Field(0.0, ge=0.0, le=1.0)
    confidence_derivation: str = ""  # explicit formula description
    sources: list[SourceAttribution] = Field(default_factory=list)


class LeadRankingOutput(BaseModel):
    """Output of the Lead Ranking Agent."""
    ranked_leads: list[RankedLead] = Field(default_factory=list)
    scoring_rubric: dict[str, float] = Field(default_factory=dict)  # dimension → weight
    total_scored: int = 0
    errors: list[str] = Field(default_factory=list)


# ── 8. Report Generation Agent ─────────────────────────────────────────────

class IntelligenceReport(BaseModel):
    """The final structured export intelligence report."""
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    product_profile: ProductProfile
    executive_summary: str = ""
    market_analysis: list[CountryScore] = Field(default_factory=list)
    ranked_leads: list[RankedLead] = Field(default_factory=list)
    rejected_leads_summary: dict[str, int] = Field(default_factory=dict)  # reason → count
    pipeline_metadata: dict[str, Any] = Field(default_factory=dict)
    source_attribution: list[str] = Field(default_factory=list)
    disclaimers: list[str] = Field(default_factory=list)


# ── 9. Outreach Content Agent ──────────────────────────────────────────────

class PersonalizationElement(BaseModel):
    """One personalization element in an outreach draft, with source."""
    element: str
    value: str
    source: str  # which field / data point this came from


class OutreachDraft(BaseModel):
    """A personalized outreach email draft."""
    lead_discovery_id: str
    company_name: str
    recipient_country: str
    subject: str
    body: str
    personalization_elements: list[PersonalizationElement] = Field(default_factory=list)
    tone: str = "professional"
    language: str = "en"
    includes_unsubscribe: bool = True
    grounded_in_verified_data: bool = True
    source_references: list[str] = Field(default_factory=list)


class OutreachContentOutput(BaseModel):
    """Output of the Outreach Content Agent."""
    drafts: list[OutreachDraft] = Field(default_factory=list)
    total_generated: int = 0
    errors: list[str] = Field(default_factory=list)


# ── Pipeline Envelope ───────────────────────────────────────────────────────

class AgentExecutionLog(BaseModel):
    """Structured log for a single agent invocation."""
    agent_name: str
    run_id: str
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    duration_ms: float = 0.0
    input_summary: str = ""
    output_summary: str = ""
    tools_used: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    retry_attempts: int = 0
    confidence: float = 0.0
    level: LogLevel = LogLevel.INFO


class PipelineResult(BaseModel):
    """Complete pipeline execution result."""
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
    status: str = "running"  # running | completed | partial | failed
    product_profile: ProductProfile | None = None
    market_intelligence: MarketIntelligenceOutput | None = None
    country_scores: CountryScoringOutput | None = None
    lead_discovery: LeadDiscoveryOutput | None = None
    lead_verification: LeadVerificationOutput | None = None
    company_intelligence: CompanyIntelligenceOutput | None = None
    lead_ranking: LeadRankingOutput | None = None
    report: IntelligenceReport | None = None
    outreach: OutreachContentOutput | None = None
    agent_logs: list[AgentExecutionLog] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
