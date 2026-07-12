"""
GlobeX AI — Export Intelligence Pipeline Orchestrator
======================================================
Chains the 9 agents in sequence with schema-validated handoffs,
structured logging, graceful degradation, and support for re-running
individual stages.

Pipeline flow::

    User Query
      → Product Understanding
      → Market Intelligence
      → Country Opportunity Scoring
      → Lead Discovery
      → Lead Verification
      → Company Intelligence
      → Lead Ranking
      → Report Generation  (parallel with →)
      → Outreach Content

If an upstream agent fails, the pipeline returns partial results with
the error context — downstream agents are skipped rather than fed bad
data.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime

from schemas import (
    AgentExecutionLog,
    LogLevel,
    PipelineResult,
)
from utils.config import get_settings
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()


class ExportIntelligencePipeline:
    """
    Orchestrates the full 9-agent export intelligence pipeline.

    Usage::

        pipeline = ExportIntelligencePipeline()
        result = await pipeline.run("organic cotton t-shirts")
    """

    def __init__(self) -> None:
        self.agent_logs: list[AgentExecutionLog] = []

    def _log_agent(
        self,
        agent_name: str,
        run_id: str,
        t0: float,
        input_summary: str = "",
        output_summary: str = "",
        tools: list[str] | None = None,
        errors: list[str] | None = None,
    ) -> AgentExecutionLog:
        """Record structured execution log for an agent."""
        elapsed = (time.perf_counter() - t0) * 1000
        entry = AgentExecutionLog(
            agent_name=agent_name,
            run_id=run_id,
            completed_at=datetime.utcnow(),
            duration_ms=elapsed,
            input_summary=input_summary,
            output_summary=output_summary,
            tools_used=tools or [],
            errors=errors or [],
            level=LogLevel.ERROR if errors else LogLevel.INFO,
        )
        self.agent_logs.append(entry)
        return entry

    async def run(
        self,
        user_query: str,
        session_context: dict | None = None,
        run_id: str | None = None,
    ) -> PipelineResult:
        """
        Execute the full 9-agent pipeline.

        Returns a ``PipelineResult`` with all intermediate outputs and
        execution logs, even if downstream agents fail.
        """
        run_id = run_id or str(uuid.uuid4())
        self.agent_logs = []
        pipeline_t0 = time.perf_counter()

        result = PipelineResult(run_id=run_id, status="running")

        log.info("Pipeline started", run_id=run_id, query=user_query[:100])

        # ── 1. Product Understanding ────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.product_understanding import run_product_understanding

            product = await run_product_understanding(
                user_query=user_query,
                session_context=session_context,
                run_id=run_id,
            )
            result.product_profile = product
            self._log_agent(
                "product_understanding", run_id, t0,
                input_summary=user_query[:100],
                output_summary=f"{product.product_name} ({product.category})",
            )
        except Exception as exc:
            self._log_agent(
                "product_understanding", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.status = "failed"
            result.errors.append(f"Product understanding failed: {str(exc)[:200]}")
            result.completed_at = datetime.utcnow()
            result.agent_logs = self.agent_logs
            log.error("Pipeline aborted at product_understanding", error=str(exc)[:200])
            return result

        # ── 2. Market Intelligence ──────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.market_intelligence import run_market_intelligence

            market_intel = await run_market_intelligence(
                product_profile=product,
                run_id=run_id,
            )
            result.market_intelligence = market_intel
            self._log_agent(
                "market_intelligence", run_id, t0,
                input_summary=product.product_name,
                output_summary=f"{len(market_intel.signals)} signals, {len(market_intel.countries_analyzed)} countries",
                tools=["internal_trade_api"],
            )
        except Exception as exc:
            self._log_agent(
                "market_intelligence", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.errors.append(f"Market intelligence failed: {str(exc)[:200]}")
            # Continue with empty data — country scoring will handle it
            from schemas import MarketIntelligenceOutput
            market_intel = MarketIntelligenceOutput(
                product_profile=product,
                errors=[str(exc)[:100]],
            )
            result.market_intelligence = market_intel

        # ── 3. Country Opportunity Scoring ──────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.country_scoring import run_country_scoring

            country_scores = await run_country_scoring(
                product_profile=product,
                market_intelligence=market_intel,
                run_id=run_id,
            )
            result.country_scores = country_scores
            self._log_agent(
                "country_scoring", run_id, t0,
                input_summary=f"{len(market_intel.signals)} signals",
                output_summary=f"{len(country_scores.scored_countries)} countries scored",
            )
        except Exception as exc:
            self._log_agent(
                "country_scoring", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.status = "partial"
            result.errors.append(f"Country scoring failed: {str(exc)[:200]}")
            result.completed_at = datetime.utcnow()
            result.agent_logs = self.agent_logs
            log.error("Pipeline degraded — no country scores", error=str(exc)[:200])
            return result

        if not country_scores.scored_countries:
            result.status = "partial"
            result.errors.append("No countries scored — cannot discover leads")
            result.completed_at = datetime.utcnow()
            result.agent_logs = self.agent_logs
            log.warning("Pipeline stopped — no countries to search for leads")
            return result

        top_countries = country_scores.scored_countries[:settings.pipeline_top_countries]

        # ── 4. Lead Discovery ───────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.lead_discovery import run_lead_discovery

            discovery = await run_lead_discovery(
                product_profile=product,
                top_countries=top_countries,
                run_id=run_id,
            )
            result.lead_discovery = discovery
            self._log_agent(
                "lead_discovery", run_id, t0,
                input_summary=f"{len(top_countries)} countries",
                output_summary=f"{len(discovery.leads)} leads ({discovery.duplicates_removed} deduped)",
                tools=["internal_trade_api"],
            )
        except Exception as exc:
            self._log_agent(
                "lead_discovery", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.status = "partial"
            result.errors.append(f"Lead discovery failed: {str(exc)[:200]}")
            # Still generate report with what we have
            log.error("Lead discovery failed — generating report without leads", error=str(exc)[:200])
            # Skip to report generation
            try:
                from agents.report_generation import run_report_generation
                report = await run_report_generation(
                    product_profile=product,
                    market_intelligence=market_intel,
                    country_scores=top_countries,
                    pipeline_metadata={"partial": True, "missing": "lead_discovery"},
                    run_id=run_id,
                )
                result.report = report
            except Exception:
                pass
            result.completed_at = datetime.utcnow()
            result.agent_logs = self.agent_logs
            return result

        if not discovery.leads:
            result.status = "partial"
            result.errors.append("No leads discovered — generating report without leads")
            try:
                from agents.report_generation import run_report_generation
                report = await run_report_generation(
                    product_profile=product,
                    market_intelligence=market_intel,
                    country_scores=top_countries,
                    pipeline_metadata={"partial": True, "missing": "leads"},
                    run_id=run_id,
                )
                result.report = report
            except Exception:
                pass
            result.completed_at = datetime.utcnow()
            result.agent_logs = self.agent_logs
            return result

        # ── 5. Lead Verification ────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.lead_verification import run_lead_verification

            verification = await run_lead_verification(
                leads=discovery.leads,
                product_profile=product,
                run_id=run_id,
            )
            result.lead_verification = verification
            self._log_agent(
                "lead_verification", run_id, t0,
                input_summary=f"{len(discovery.leads)} leads",
                output_summary=f"{len(verification.verified_leads)} verified, {len(verification.rejected_leads)} rejected",
            )
        except Exception as exc:
            self._log_agent(
                "lead_verification", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.errors.append(f"Lead verification failed: {str(exc)[:200]}")
            # Treat all as unverified but continue
            from schemas import LeadVerificationOutput, VerifiedLead, VerificationStatus
            verification = LeadVerificationOutput(
                verified_leads=[
                    VerifiedLead(
                        discovery_id=l.discovery_id,
                        company_name=l.company_name,
                        company_name_normalized=l.company_name_normalized,
                        country=l.country,
                        country_code=l.country_code,
                        website=l.website, email=l.email, phone=l.phone,
                        address=l.address, linkedin=l.linkedin,
                        industry=l.industry,
                        import_volume=l.import_volume,
                        import_volume_unit=l.import_volume_unit,
                        verification_status=VerificationStatus.SKIPPED,
                        sources=l.sources,
                        overall_confidence=l.overall_confidence * 0.5,
                    )
                    for l in discovery.leads
                ],
                total_checked=len(discovery.leads),
                errors=[str(exc)[:100]],
            )
            result.lead_verification = verification

        if not verification.verified_leads:
            result.status = "partial"
            result.errors.append("All leads rejected during verification")
            try:
                from agents.report_generation import run_report_generation
                report = await run_report_generation(
                    product_profile=product,
                    market_intelligence=market_intel,
                    country_scores=top_countries,
                    lead_verification=verification,
                    pipeline_metadata={"partial": True, "missing": "verified_leads"},
                    run_id=run_id,
                )
                result.report = report
            except Exception:
                pass
            result.completed_at = datetime.utcnow()
            result.agent_logs = self.agent_logs
            return result

        # ── 6. Company Intelligence ─────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.company_intelligence import run_company_intelligence

            company_intel = await run_company_intelligence(
                verified_leads=verification.verified_leads,
                run_id=run_id,
            )
            result.company_intelligence = company_intel
            self._log_agent(
                "company_intelligence", run_id, t0,
                input_summary=f"{len(verification.verified_leads)} leads",
                output_summary=f"{len(company_intel.enriched_leads)} enriched ({company_intel.enrichment_rate:.0%} rate)",
            )
        except Exception as exc:
            self._log_agent(
                "company_intelligence", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.errors.append(f"Company intelligence failed: {str(exc)[:200]}")
            # Build minimal enriched leads to continue
            from schemas import CompanyIntelligenceOutput, EnrichedLead
            company_intel = CompanyIntelligenceOutput(
                enriched_leads=[
                    EnrichedLead(
                        discovery_id=v.discovery_id,
                        company_name=v.company_name,
                        company_name_normalized=v.company_name_normalized,
                        country=v.country, country_code=v.country_code,
                        website=v.website, email=v.email, phone=v.phone,
                        address=v.address, linkedin=v.linkedin,
                        industry=v.industry,
                        product_relevance_score=v.product_relevance_score,
                        import_volume=v.import_volume,
                        import_volume_unit=v.import_volume_unit,
                        verification_status=v.verification_status,
                        sources=v.sources,
                        overall_confidence=v.overall_confidence,
                    )
                    for v in verification.verified_leads
                ],
                errors=[str(exc)[:100]],
            )
            result.company_intelligence = company_intel

        # ── 7. Lead Ranking ─────────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.lead_ranking import run_lead_ranking

            ranking = await run_lead_ranking(
                enriched_leads=company_intel.enriched_leads,
                country_scores=top_countries,
                run_id=run_id,
            )
            result.lead_ranking = ranking
            self._log_agent(
                "lead_ranking", run_id, t0,
                input_summary=f"{len(company_intel.enriched_leads)} leads",
                output_summary=f"{len(ranking.ranked_leads)} ranked, top={ranking.ranked_leads[0].composite_score:.0f}" if ranking.ranked_leads else "0 ranked",
            )
        except Exception as exc:
            self._log_agent(
                "lead_ranking", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.errors.append(f"Lead ranking failed: {str(exc)[:200]}")
            from schemas import LeadRankingOutput
            ranking = LeadRankingOutput(errors=[str(exc)[:100]])
            result.lead_ranking = ranking

        # ── 8. Report Generation ────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.report_generation import run_report_generation

            pipeline_elapsed = (time.perf_counter() - pipeline_t0) * 1000
            report = await run_report_generation(
                product_profile=product,
                market_intelligence=market_intel,
                country_scores=top_countries,
                lead_ranking=ranking,
                lead_verification=verification,
                pipeline_metadata={
                    "run_id": run_id,
                    "pipeline_duration_ms": round(pipeline_elapsed, 1),
                    "agents_completed": len(self.agent_logs),
                    "errors": result.errors,
                },
                run_id=run_id,
            )
            result.report = report
            self._log_agent(
                "report_generation", run_id, t0,
                input_summary="all pipeline outputs",
                output_summary=f"report {report.report_id}, {len(report.ranked_leads)} leads",
            )
        except Exception as exc:
            self._log_agent(
                "report_generation", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.errors.append(f"Report generation failed: {str(exc)[:200]}")

        # ── 9. Outreach Content ─────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            from agents.outreach_content import run_outreach_content

            outreach = await run_outreach_content(
                top_leads=ranking.ranked_leads[:settings.pipeline_top_leads_for_outreach],
                product_profile=product,
                run_id=run_id,
            )
            result.outreach = outreach
            self._log_agent(
                "outreach_content", run_id, t0,
                input_summary=f"top {min(len(ranking.ranked_leads), settings.pipeline_top_leads_for_outreach)} leads",
                output_summary=f"{outreach.total_generated} drafts",
            )
        except Exception as exc:
            self._log_agent(
                "outreach_content", run_id, t0,
                errors=[str(exc)[:200]],
            )
            result.errors.append(f"Outreach content failed: {str(exc)[:200]}")

        # ── Finalise ───────────────────────────────────────────────────
        pipeline_elapsed = (time.perf_counter() - pipeline_t0) * 1000
        result.completed_at = datetime.utcnow()
        result.agent_logs = self.agent_logs
        result.status = "completed" if not result.errors else "partial"

        log.info(
            "Pipeline complete",
            run_id=run_id,
            status=result.status,
            agents_run=len(self.agent_logs),
            errors=len(result.errors),
            total_duration_ms=round(pipeline_elapsed, 1),
        )

        return result
