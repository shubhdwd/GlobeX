"""
GlobeX AI — Pipeline Agent Tests
=================================
Unit tests for the 9-agent export intelligence pipeline.
Tests focus on schema validation, data flow, and edge-case handling
without requiring external API access or LLM calls.
"""
from __future__ import annotations

import asyncio
import os
import uuid

# Set dummy API key for testing so pydantic_settings doesn't fail
os.environ["GOOGLE_API_KEY"] = "test_key_for_pipeline"

import pytest

from schemas import (
    CompanyEnrichment,
    CompanyIntelligenceOutput,
    CountryScore,
    CountryScoringOutput,
    DiscoveredLead,
    EnrichedLead,
    FieldWithConfidence,
    HSCodeCandidate,
    IntelligenceReport,
    LeadDiscoveryOutput,
    LeadRankingOutput,
    LeadSubScore,
    LeadVerificationOutput,
    LogLevel,
    MarketIntelligenceOutput,
    MarketSignal,
    OutreachContentOutput,
    OutreachDraft,
    PersonalizationElement,
    PipelineResult,
    ProductProfile,
    RankedLead,
    RejectedLead,
    RejectionReason,
    ScoreDimension,
    SourceAttribution,
    VerificationCheck,
    VerificationStatus,
    VerifiedLead,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _make_product_profile(**overrides) -> ProductProfile:
    defaults = {
        "product_name": "Organic Cotton T-Shirts",
        "category": "Textiles",
        "subcategory": "Ready-made Garments",
        "hs_code_candidates": [
            HSCodeCandidate(code="61091000", description="T-shirts, knitted, of cotton", confidence=0.85),
        ],
        "key_attributes": ["organic", "cotton", "knitted"],
        "target_use_cases": ["casual wear", "retail"],
        "confidence": 0.85,
    }
    defaults.update(overrides)
    return ProductProfile(**defaults)


def _make_market_signals(countries: list[str] | None = None) -> list[MarketSignal]:
    countries = countries or ["United States", "Germany", "UAE"]
    source = SourceAttribution(source_name="test_dataset", source_type="dataset")
    signals = []
    for i, c in enumerate(countries):
        signals.append(MarketSignal(
            country=c, signal_type="demand_indicator",
            metric_name="demand_score", metric_value=80 - i * 10,
            unit="score_0_100", source=source,
        ))
        signals.append(MarketSignal(
            country=c, signal_type="export_trend",
            metric_name="cagr_growth_rate", metric_value=str(15 - i * 3),
            unit="percent", source=source,
        ))
        signals.append(MarketSignal(
            country=c, signal_type="import_trend",
            metric_name="tariff_rate", metric_value=str(5 + i * 3),
            unit="percent", source=source,
        ))
        signals.append(MarketSignal(
            country=c, signal_type="import_trend",
            metric_name="trade_value", metric_value=50_000_000 - i * 15_000_000,
            unit="USD", source=source,
        ))
    return signals


def _make_discovered_lead(name: str = "TestCo", country: str = "US", **overrides) -> DiscoveredLead:
    defaults = {
        "company_name": name,
        "company_name_normalized": name.lower(),
        "country": country,
        "website": FieldWithConfidence(value=f"https://{name.lower()}.com", confidence=0.8, source="dataset"),
        "email": FieldWithConfidence(value=f"info@{name.lower()}.com", confidence=0.7, source="dataset"),
        "industry": "Textiles",
        "import_volume": 5_000_000,
        "import_volume_unit": "USD",
        "sources": [SourceAttribution(source_name="test_dataset", source_type="dataset")],
        "overall_confidence": 0.75,
    }
    defaults.update(overrides)
    return DiscoveredLead(**defaults)


def _make_verified_lead(name: str = "TestCo", country: str = "US", **overrides) -> VerifiedLead:
    defaults = {
        "discovery_id": str(uuid.uuid4()),
        "company_name": name,
        "company_name_normalized": name.lower(),
        "country": country,
        "website": FieldWithConfidence(value=f"https://{name.lower()}.com", confidence=0.9, source="verified"),
        "email": FieldWithConfidence(value=f"info@{name.lower()}.com", confidence=0.7, source="dataset"),
        "industry": "Textiles",
        "import_volume": 5_000_000,
        "import_volume_unit": "USD",
        "verification_status": VerificationStatus.VERIFIED,
        "sources": [SourceAttribution(source_name="test_dataset", source_type="dataset")],
        "overall_confidence": 0.8,
    }
    defaults.update(overrides)
    return VerifiedLead(**defaults)


def _make_enriched_lead(name: str = "TestCo", country: str = "US", **overrides) -> EnrichedLead:
    defaults = {
        "discovery_id": str(uuid.uuid4()),
        "company_name": name,
        "company_name_normalized": name.lower(),
        "country": country,
        "website": FieldWithConfidence(value=f"https://{name.lower()}.com", confidence=0.9, source="verified"),
        "email": FieldWithConfidence(value=f"info@{name.lower()}.com", confidence=0.7, source="dataset"),
        "industry": "Textiles",
        "import_volume": 5_000_000,
        "import_volume_unit": "USD",
        "verification_status": VerificationStatus.VERIFIED,
        "sources": [SourceAttribution(source_name="test_dataset", source_type="dataset")],
        "overall_confidence": 0.8,
        "enrichment": CompanyEnrichment(
            estimated_size="medium",
            import_history_summary="Recorded bilateral import volume: $5,000,000 USD",
            activity_signals=["Active web presence", "Email contact available"],
        ),
    }
    defaults.update(overrides)
    return EnrichedLead(**defaults)


# ── Schema Validation Tests ──────────────────────────────────────────────────

class TestProductProfile:
    def test_valid_profile(self):
        profile = _make_product_profile()
        assert profile.product_name == "Organic Cotton T-Shirts"
        assert profile.category == "Textiles"
        assert len(profile.hs_code_candidates) == 1
        assert profile.hs_code_candidates[0].source == "ai_estimated"

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="product_name must not be empty"):
            ProductProfile(product_name="", category="Test")

    def test_whitespace_name_raises(self):
        with pytest.raises(ValueError, match="product_name must not be empty"):
            ProductProfile(product_name="   ", category="Test")

    def test_confidence_bounds(self):
        with pytest.raises(ValueError):
            ProductProfile(product_name="Test", category="Test", confidence=1.5)
        with pytest.raises(ValueError):
            ProductProfile(product_name="Test", category="Test", confidence=-0.1)


class TestFieldWithConfidence:
    def test_present_field(self):
        f = FieldWithConfidence(value="https://example.com", confidence=0.9, source="dataset")
        assert f.is_present is True

    def test_missing_field(self):
        f = FieldWithConfidence()
        assert f.is_present is False
        assert f.confidence == 0.0
        assert f.source == "missing"

    def test_empty_string_is_not_present(self):
        f = FieldWithConfidence(value="", confidence=0.5, source="dataset")
        assert f.is_present is False

    def test_whitespace_is_not_present(self):
        f = FieldWithConfidence(value="  ", confidence=0.5, source="dataset")
        assert f.is_present is False


class TestMarketSignal:
    def test_signal_with_source(self):
        source = SourceAttribution(source_name="test", source_type="dataset")
        signal = MarketSignal(
            country="US",
            signal_type="demand_indicator",
            metric_name="demand_score",
            metric_value=85,
            source=source,
        )
        assert signal.source.source_type == "dataset"
        assert signal.metric_value == 85

    def test_signal_string_value(self):
        source = SourceAttribution(source_name="test", source_type="dataset")
        signal = MarketSignal(
            country="US",
            signal_type="export_trend",
            metric_name="cagr_growth_rate",
            metric_value="12.5%",
            source=source,
        )
        assert signal.metric_value == "12.5%"


class TestDiscoveredLead:
    def test_empty_company_name_raises(self):
        with pytest.raises(ValueError, match="company_name must not be empty"):
            DiscoveredLead(company_name="", country="US")

    def test_auto_discovery_id(self):
        lead = _make_discovered_lead()
        assert lead.discovery_id  # auto-generated UUID
        assert len(lead.discovery_id) == 36  # UUID format


class TestLeadVerification:
    def test_verified_lead_status(self):
        lead = _make_verified_lead()
        assert lead.verification_status == VerificationStatus.VERIFIED

    def test_rejected_lead(self):
        rejected = RejectedLead(
            discovery_id="test-123",
            company_name="BadCo",
            country="XX",
            rejection_reason=RejectionReason.WEBSITE_UNREACHABLE,
            rejection_detail="Connection timed out",
        )
        assert rejected.rejection_reason == RejectionReason.WEBSITE_UNREACHABLE


class TestCountryScoring:
    def test_score_dimension_weights(self):
        dim = ScoreDimension(
            dimension="trade_volume",
            raw_value=50_000_000,
            normalized_score=80.0,
            weight=0.3,
            weighted_score=24.0,
        )
        assert dim.weighted_score == pytest.approx(dim.normalized_score * dim.weight)

    def test_country_score(self):
        score = CountryScore(
            country="US",
            composite_score=72.5,
            rank=1,
            recommendation="Strong opportunity",
        )
        assert score.rank == 1
        assert 0 <= score.composite_score <= 100


class TestLeadRanking:
    def test_ranked_lead_scores(self):
        lead = RankedLead(
            rank=1,
            discovery_id="test-123",
            company_name="TestCo",
            company_name_normalized="testco",
            country="US",
            composite_score=85.0,
            overall_confidence=0.9,
        )
        assert lead.rank == 1
        assert lead.composite_score == 85.0


class TestIntelligenceReport:
    def test_report_structure(self):
        profile = _make_product_profile()
        report = IntelligenceReport(
            product_profile=profile,
            executive_summary="Test summary",
            disclaimers=["HS codes are AI-estimated."],
        )
        assert report.report_id  # auto-generated
        assert report.generated_at is not None
        assert "AI-estimated" in report.disclaimers[0]

    def test_report_serialization(self):
        profile = _make_product_profile()
        report = IntelligenceReport(
            product_profile=profile,
            executive_summary="Test",
        )
        data = report.model_dump(mode="json")
        assert "report_id" in data
        assert "product_profile" in data
        assert data["product_profile"]["product_name"] == "Organic Cotton T-Shirts"


class TestPipelineResult:
    def test_empty_pipeline(self):
        result = PipelineResult(status="running")
        assert result.status == "running"
        assert result.product_profile is None
        assert result.report is None
        assert result.errors == []

    def test_pipeline_with_product(self):
        profile = _make_product_profile()
        result = PipelineResult(
            status="partial",
            product_profile=profile,
            errors=["Market intelligence failed"],
        )
        assert result.status == "partial"
        assert result.product_profile.product_name == "Organic Cotton T-Shirts"
        assert len(result.errors) == 1


# ── Agent Logic Tests ────────────────────────────────────────────────────────

class TestCountryScoringAgent:
    """Test the country scoring agent's pure scoring logic."""

    def test_scoring_functions(self):
        """Import and test individual scoring functions."""
        from agents.country_scoring import _aggregate_signals_by_country, _to_float

        signals = _make_market_signals(["US", "DE"])
        per_country = _aggregate_signals_by_country(signals)

        assert "US" in per_country
        assert "DE" in per_country
        assert per_country["US"]["demand_score"] == 80
        assert _to_float("12.5%") == 12.5
        assert _to_float(None) is None
        assert _to_float("invalid") is None

    @pytest.mark.asyncio
    async def test_scoring_runs(self):
        """Full agent run with test data."""
        from agents.country_scoring import run_country_scoring

        profile = _make_product_profile()
        market_intel = MarketIntelligenceOutput(
            product_profile=profile,
            signals=_make_market_signals(),
            countries_analyzed=["United States", "Germany", "UAE"],
        )

        result = await run_country_scoring(profile, market_intel)
        assert isinstance(result, CountryScoringOutput)
        assert len(result.scored_countries) == 3
        assert result.scored_countries[0].rank == 1
        # First country should have highest score
        assert result.scored_countries[0].composite_score >= result.scored_countries[1].composite_score

    @pytest.mark.asyncio
    async def test_empty_signals(self):
        """Graceful handling when no signals available."""
        from agents.country_scoring import run_country_scoring

        profile = _make_product_profile()
        market_intel = MarketIntelligenceOutput(
            product_profile=profile,
            signals=[],
            countries_analyzed=[],
        )

        result = await run_country_scoring(profile, market_intel)
        assert result.scored_countries == []
        assert len(result.errors) > 0


class TestLeadRankingAgent:
    """Test the lead ranking agent's scoring logic."""

    @pytest.mark.asyncio
    async def test_ranking_runs(self):
        from agents.lead_ranking import run_lead_ranking

        leads = [
            _make_enriched_lead("AlphaCo", "US", import_volume=10_000_000),
            _make_enriched_lead("BetaCo", "DE", import_volume=3_000_000),
            _make_enriched_lead("GammaCo", "UAE", import_volume=500_000),
        ]

        result = await run_lead_ranking(leads)
        assert isinstance(result, LeadRankingOutput)
        assert len(result.ranked_leads) == 3
        assert result.ranked_leads[0].rank == 1
        # Higher import volume should score higher
        assert result.ranked_leads[0].composite_score >= result.ranked_leads[-1].composite_score

    @pytest.mark.asyncio
    async def test_empty_leads(self):
        from agents.lead_ranking import run_lead_ranking
        result = await run_lead_ranking([])
        assert result.ranked_leads == []
        assert result.total_scored == 0


class TestCompanyIntelligenceAgent:
    """Test company enrichment logic."""

    @pytest.mark.asyncio
    async def test_enrichment_runs(self):
        from agents.company_intelligence import run_company_intelligence

        leads = [_make_verified_lead("TestCo")]
        result = await run_company_intelligence(leads)
        assert isinstance(result, CompanyIntelligenceOutput)
        assert len(result.enriched_leads) == 1
        assert result.enriched_leads[0].enrichment.estimated_size is not None

    @pytest.mark.asyncio
    async def test_size_estimation(self):
        from agents.company_intelligence import _estimate_size_from_volume

        size, _ = _estimate_size_from_volume(200_000_000)
        assert size == "large"

        size, _ = _estimate_size_from_volume(50_000_000)
        assert size == "medium"

        size, _ = _estimate_size_from_volume(5_000_000)
        assert size == "small"

        size, _ = _estimate_size_from_volume(500_000)
        assert size == "micro"

        size, _ = _estimate_size_from_volume(None)
        assert size == "unknown"


# ── Cross-Agent Data Flow Tests ──────────────────────────────────────────────

class TestDataFlowIntegrity:
    """Verify that data structures flow correctly between agents."""

    def test_product_to_market_intel(self):
        profile = _make_product_profile()
        intel = MarketIntelligenceOutput(
            product_profile=profile,
            signals=_make_market_signals(),
        )
        assert intel.product_profile.product_name == profile.product_name

    def test_verified_to_enriched(self):
        vl = _make_verified_lead()
        el = EnrichedLead(
            discovery_id=vl.discovery_id,
            company_name=vl.company_name,
            company_name_normalized=vl.company_name_normalized,
            country=vl.country,
            website=vl.website,
            email=vl.email,
            industry=vl.industry,
            import_volume=vl.import_volume,
            verification_status=vl.verification_status,
            sources=vl.sources,
            overall_confidence=vl.overall_confidence,
        )
        assert el.discovery_id == vl.discovery_id
        assert el.website.confidence == vl.website.confidence

    def test_enriched_to_ranked(self):
        el = _make_enriched_lead()
        rl = RankedLead(
            rank=1,
            discovery_id=el.discovery_id,
            company_name=el.company_name,
            company_name_normalized=el.company_name_normalized,
            country=el.country,
            website=el.website,
            industry=el.industry,
            import_volume=el.import_volume,
            enrichment=el.enrichment,
            composite_score=75.0,
            overall_confidence=el.overall_confidence,
            sources=el.sources,
        )
        assert rl.company_name == el.company_name
        assert rl.enrichment.estimated_size == "medium"

    def test_pipeline_result_serialization(self):
        """Ensure the entire pipeline result can be serialized to JSON."""
        profile = _make_product_profile()
        result = PipelineResult(
            status="completed",
            product_profile=profile,
            report=IntelligenceReport(
                product_profile=profile,
                executive_summary="Test report",
            ),
        )
        data = result.model_dump(mode="json")
        assert data["status"] == "completed"
        assert data["report"]["executive_summary"] == "Test report"


# ── Resilience Tests ─────────────────────────────────────────────────────────

class TestResilience:
    def test_error_classification(self):
        from resilience import classify_error, ErrorCategory

        assert classify_error(ConnectionError("refused")) == ErrorCategory.TRANSIENT
        assert classify_error(asyncio.TimeoutError()) == ErrorCategory.TRANSIENT
        assert classify_error(ValueError("bad input")) == ErrorCategory.UNKNOWN

    def test_source_result(self):
        from resilience import SourceResult

        result = SourceResult(
            source_name="test",
            success=True,
            data={"key": "value"},
            duration_ms=42.5,
        )
        assert result.success is True
        log_dict = result.to_log_dict()
        assert log_dict["source"] == "test"
        assert log_dict["duration_ms"] == 42.5


# ── RAG Pipeline Tests ──────────────────────────────────────────────────────

class TestRAGPipeline:
    @pytest.mark.asyncio
    async def test_pipeline_initialises(self):
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline()
        await pipeline.initialise()
        assert pipeline._ready is True
        assert pipeline.document_count > 0

    @pytest.mark.asyncio
    async def test_retrieve_returns_results(self):
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline()
        await pipeline.initialise()
        results = await pipeline.retrieve("HS code classification")
        assert isinstance(results, list)
        assert len(results) > 0
        assert "content" in results[0]
        assert "metadata" in results[0]

    @pytest.mark.asyncio
    async def test_format_context(self):
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline()
        await pipeline.initialise()
        context = await pipeline.format_context("import duty calculation")
        assert isinstance(context, str)
        assert len(context) > 0

    @pytest.mark.asyncio
    async def test_empty_pipeline_returns_empty(self):
        from rag.pipeline import RAGPipeline

        pipeline = RAGPipeline()
        # Don't initialise — simulate failure
        results = await pipeline.retrieve("anything")
        assert results == []


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
