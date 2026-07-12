"""
GlobeX AI — FastAPI Routes
REST API endpoints for chat, sessions, tools, and RAG management.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from agents.globex_agent import globex_agent
from database.models import Session, get_db
from memory.memory_manager import MemoryManager
from rag.pipeline import rag_pipeline
from tools.trade_tools import (
    country_rules,
    duty_calculator,
    hs_code_lookup,
    invoice_generator,
    packing_list_generator,
)
from utils.config import get_settings
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()
router = APIRouter()


# ── Request / Response Schemas ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str | None = Field(None, description="Existing session ID; omit to start new session")
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str
    tools_used: list[str]
    rag_used: bool
    tool_results: dict[str, Any]


class SessionInfo(BaseModel):
    session_id: str
    company_name: str | None
    product_category: str | None
    destination_country: str | None
    message_count: int


class HSCodeRequest(BaseModel):
    product_name: str


class DutyRequest(BaseModel):
    product: str
    destination_country: str
    product_value_usd: float
    hs_code: str = ""


class CountryRulesRequest(BaseModel):
    country: str
    product_category: str = ""


class InvoiceRequest(BaseModel):
    seller_name: str
    seller_address: str
    buyer_name: str
    buyer_address: str
    product_description: str
    quantity: float
    unit: str
    unit_price_usd: float
    incoterm: str = "FOB"
    payment_terms: str = "T/T 30 days"
    country_of_origin: str = "India"
    hs_code: str = ""
    freight_usd: float = 0.0
    insurance_usd: float = 0.0


class PackingListRequest(BaseModel):
    shipper_name: str
    consignee_name: str
    product_description: str
    number_of_packages: int
    package_type: str
    gross_weight_per_package_kg: float
    net_weight_per_package_kg: float
    dimensions_cm: str
    marks_and_numbers: str = "As per Commercial Invoice"


class RAGQueryRequest(BaseModel):
    query: str
    category: str | None = None
    k: int = 5


# ── Pipeline Request / Response Schemas ──────────────────────────────────────

class PipelineRunRequest(BaseModel):
    """Request to run the full export intelligence pipeline."""
    query: str = Field(..., min_length=1, max_length=4000, description="Product/market query")
    session_id: str | None = Field(None, description="Optional session for context")


class PipelineStatusResponse(BaseModel):
    run_id: str
    status: str
    agents_completed: int
    errors: list[str]
    has_report: bool
    has_outreach: bool


# Keep legacy schemas for backward compatibility
class MarketResearchRequest(BaseModel):
    product: str
    target_regions: list[str] | None = None
    user_industry: str | None = None


class LeadScoringAgentRequest(BaseModel):
    buyer: dict[str, Any]
    product: dict[str, Any] | None = None


class OutreachAgentRequest(BaseModel):
    buyer: dict[str, Any]
    sender: dict[str, Any]
    tone: str
    language: str
    custom_context: str | None = None


# ── Pipeline Results Database Persistence ──
from database.models import PipelineRun
import json
from schemas import PipelineResult



# ── Chat Endpoints ───────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, summary="Main agent chat endpoint")
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """
    Send a message to GlobeX AI.
    Routes export-intelligence queries through the 9-agent pipeline;
    simple conversational queries still use the original GlobeX agent.
    """
    session_id = request.session_id or str(uuid.uuid4())
    memory = MemoryManager(db)

    try:
        # Detect if this is an export intelligence query
        msg_lower = request.message.lower()
        pipeline_keywords = [
            "find buyers", "export", "market research", "lead",
            "discover", "opportunities", "importers", "target market",
            "expansion", "trade partners", "pipeline",
        ]
        is_pipeline_query = any(kw in msg_lower for kw in pipeline_keywords)

        if is_pipeline_query:
            # Route through the 9-agent pipeline
            from agents.pipeline import ExportIntelligencePipeline

            pipeline = ExportIntelligencePipeline()
            session_ctx = None
            try:
                ctx_str = await memory.get_session_context_string(session_id)
                if ctx_str and ctx_str != "No context stored yet.":
                    session_ctx = {"raw": ctx_str}
            except Exception:
                pass

            result = await pipeline.run(
                user_query=request.message,
                session_context=session_ctx,
            )

            # Cache the result for later retrieval in DB
            run_record = PipelineRun(
                id=result.run_id,
                session_id=session_id,
                status=result.status,
                result_json=result.model_dump_json()
            )
            db.add(run_record)
            await db.commit()

            # Build a summary response for the chat interface
            report = result.report
            if report:
                response_text = report.executive_summary
                if report.ranked_leads:
                    response_text += "\n\n**Top Leads:**\n"
                    for rl in report.ranked_leads[:5]:
                        response_text += f"- {rl.company_name} ({rl.country}) — Score: {rl.composite_score:.0f}/100\n"
                if report.disclaimers:
                    response_text += "\n\n" + "\n".join(f"⚠️ {d}" for d in report.disclaimers)
            else:
                response_text = f"Pipeline completed with status: {result.status}. "
                if result.errors:
                    response_text += f"Errors: {'; '.join(result.errors[:3])}"

            # Persist the exchange in session memory
            await memory.add_message(session_id, "user", request.message)
            await memory.add_message(session_id, "assistant", response_text)

            tools_used = [al.agent_name for al in result.agent_logs]

            return ChatResponse(
                session_id=session_id,
                response=response_text,
                intent="export_intelligence_pipeline",
                tools_used=tools_used,
                rag_used=False,
                tool_results={"pipeline_run_id": result.run_id, "status": result.status},
            )

        # Fallback: original conversational agent for non-pipeline queries
        result = await globex_agent.chat(
            session_id=session_id,
            user_message=request.message,
            memory=memory,
        )
        return ChatResponse(session_id=session_id, **result)
    except Exception as exc:
        log.error("Chat error", error=str(exc), session_id=session_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent error: {str(exc)}",
        )


@router.post("/chat/stream", summary="Streaming chat endpoint (Server-Sent Events)")
async def chat_stream(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Stream the agent response token-by-token using SSE."""
    session_id = request.session_id or str(uuid.uuid4())
    memory = MemoryManager(db)

    async def event_generator() -> AsyncGenerator[str, None]:
        yield f'data: {{"session_id": "{session_id}"}}\n\n'
        try:
            async for token in globex_agent.chat_stream(session_id, request.message, memory):
                yield f"data: {{\"token\": {json.dumps(token)}}}\n\n"
        except Exception as exc:
            yield f'data: {{"error": {json.dumps(str(exc))}}}\n\n'
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"X-Session-Id": session_id},
    )


# ── Session Endpoints ────────────────────────────────────────────────────────

@router.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)) -> SessionInfo:
    """Retrieve session information and context."""
    result = await db.execute(
        select(Session)
        .options(selectinload(Session.messages))
        .where(Session.id == session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    msg_count = len(session.messages)

    return SessionInfo(
        session_id=session.id,
        company_name=session.company_name,
        product_category=session.product_category,
        destination_country=session.destination_country,
        message_count=msg_count,
    )


@router.get("/sessions/{session_id}/history")
async def get_history(session_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Get conversation history for a session."""
    memory = MemoryManager(db)
    history = await memory.get_conversation_history(session_id)
    return {"session_id": session_id, "messages": history, "count": len(history)}


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Delete a session and all its messages."""
    result = await db.execute(select(Session).where(Session.id == session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    await db.delete(session)
    await db.commit()
    return {"message": f"Session {session_id} deleted"}


# ── Direct Tool Endpoints ────────────────────────────────────────────────────

@router.post("/tools/hs-code", summary="Direct HS Code Lookup")
async def lookup_hs_code(request: HSCodeRequest) -> dict:
    """Look up HS code for a product directly."""
    try:
        return await hs_code_lookup.ainvoke({"product_name": request.product_name})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/tools/duty-calculator", summary="Import Duty Calculator")
async def calculate_duty(request: DutyRequest) -> dict:
    """Calculate import duty for a product and country."""
    try:
        return await duty_calculator.ainvoke(request.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/tools/country-rules", summary="Country Trade Rules")
async def get_country_rules(request: CountryRulesRequest) -> dict:
    """Get trade rules for a specific country."""
    try:
        return await country_rules.ainvoke(request.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/tools/invoice", summary="Generate Commercial Invoice")
async def generate_invoice(request: InvoiceRequest) -> dict:
    """Generate a commercial invoice for an export shipment."""
    try:
        return await invoice_generator.ainvoke(request.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/tools/packing-list", summary="Generate Packing List")
async def generate_packing_list(request: PackingListRequest) -> dict:
    """Generate a packing list for an export shipment."""
    try:
        return await packing_list_generator.ainvoke(request.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── RAG Endpoints ────────────────────────────────────────────────────────────

@router.post("/rag/query", summary="Direct RAG Knowledge Query")
async def query_knowledge_base(request: RAGQueryRequest) -> dict:
    """Query the trade knowledge base directly."""
    try:
        chunks = await rag_pipeline.retrieve(request.query, k=request.k, category_filter=request.category)
        return {
            "query": request.query,
            "results": chunks,
            "count": len(chunks),
            "total_documents": rag_pipeline.document_count,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/rag/status", summary="RAG System Status")
async def rag_status() -> dict:
    """Check the status of the RAG knowledge base."""
    return {
        "status": "operational",
        "document_count": rag_pipeline.document_count,
        "collection": "globex_trade_knowledge",
    }


# ── Pipeline Endpoints ────────────────────────────────────────────────────────

@router.post("/pipeline/run", summary="Run export intelligence pipeline")
async def run_pipeline(
    request: PipelineRunRequest,
    db: AsyncSession = Depends(get_db)
) -> dict:
    """
    Run the full 9-agent export intelligence pipeline for a product query.
    Returns the complete pipeline result including report and outreach drafts.
    """
    from agents.pipeline import ExportIntelligencePipeline

    try:
        pipeline = ExportIntelligencePipeline()
        result = await pipeline.run(
            user_query=request.query,
            session_context=None,
        )

        # Cache the result in DB
        run_record = PipelineRun(
            id=result.run_id,
            status=result.status,
            result_json=result.model_dump_json()
        )
        db.add(run_record)
        await db.commit()

        return result.model_dump(mode="json")
    except Exception as exc:
        log.error("Pipeline execution failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/pipeline/{run_id}/status", response_model=PipelineStatusResponse, summary="Pipeline run status")
async def get_pipeline_status(run_id: str, db: AsyncSession = Depends(get_db)) -> PipelineStatusResponse:
    """Get the status of a pipeline run."""
    run_record = await db.get(PipelineRun, run_id)
    if not run_record:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    
    result = PipelineResult.model_validate_json(run_record.result_json)

    return PipelineStatusResponse(
        run_id=result.run_id,
        status=result.status,
        agents_completed=len(result.agent_logs),
        errors=result.errors,
        has_report=result.report is not None,
        has_outreach=result.outreach is not None,
    )


@router.get("/pipeline/{run_id}/report", summary="Get pipeline report")
async def get_pipeline_report(run_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Get the final intelligence report from a pipeline run."""
    run_record = await db.get(PipelineRun, run_id)
    if not run_record:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
        
    result = PipelineResult.model_validate_json(run_record.result_json)
    if not result.report:
        raise HTTPException(status_code=404, detail="No report generated for this run")

    return result.report.model_dump(mode="json")


@router.post("/pipeline/{run_id}/rerun/{agent_name}", summary="Re-run a single pipeline agent")
async def rerun_pipeline_agent(run_id: str, agent_name: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Re-run a specific agent in the pipeline using cached intermediate results."""
    run_record = await db.get(PipelineRun, run_id)
    if not run_record:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
        
    result = PipelineResult.model_validate_json(run_record.result_json)

    valid_agents = [
        "product_understanding", "market_intelligence", "country_scoring",
        "lead_discovery", "lead_verification", "company_intelligence",
        "lead_ranking", "report_generation", "outreach_content",
    ]
    if agent_name not in valid_agents:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid agent name. Valid agents: {', '.join(valid_agents)}",
        )

    # For now, return the cached result for that agent stage
    stage_data = getattr(result, agent_name.replace("_generation", "").replace("_content", ""), None)
    if stage_data is None:
        raise HTTPException(status_code=404, detail=f"No cached data for agent '{agent_name}'")

    return {"agent": agent_name, "status": "cached", "data": stage_data.model_dump(mode="json") if hasattr(stage_data, 'model_dump') else str(stage_data)}


# ── Legacy Agent Endpoints (route through pipeline agents) ───────────────────

@router.post("/agents/market-research", summary="Market Research (via pipeline agent)")
async def agent_market_research(request: MarketResearchRequest) -> dict:
    """Analyze export markets using the pipeline's Market Intelligence agent."""
    try:
        from agents.product_understanding import run_product_understanding
        from agents.market_intelligence import run_market_intelligence

        product = await run_product_understanding(user_query=request.product)
        result = await run_market_intelligence(product_profile=product)
        return result.model_dump(mode="json")
    except Exception as exc:
        log.error("Market research agent failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/agents/lead-scoring", summary="Lead Scoring (via pipeline agent)")
async def agent_lead_scoring(request: LeadScoringAgentRequest) -> dict:
    """Score a lead using the pipeline's Lead Ranking agent."""
    try:
        from schemas import EnrichedLead, FieldWithConfidence
        buyer = request.buyer

        # Build a minimal EnrichedLead from the request
        lead = EnrichedLead(
            discovery_id=str(uuid.uuid4()),
            company_name=buyer.get("companyName", "Unknown"),
            company_name_normalized=buyer.get("companyName", "unknown").lower(),
            country=buyer.get("country", "Unknown"),
            website=FieldWithConfidence(
                value=buyer.get("website"),
                confidence=0.8 if buyer.get("website") else 0.0,
                source="user_input",
            ),
            email=FieldWithConfidence(
                value=buyer.get("email"),
                confidence=0.8 if buyer.get("email") else 0.0,
                source="user_input",
            ),
            industry=buyer.get("industry"),
            import_volume=float(buyer.get("importVolume", 0)) if buyer.get("importVolume") else None,
        )

        from agents.lead_ranking import run_lead_ranking
        result = await run_lead_ranking(enriched_leads=[lead])
        if result.ranked_leads:
            ranked = result.ranked_leads[0]
            return ranked.model_dump(mode="json")
        return {"score": 0, "error": "Could not score lead"}
    except Exception as exc:
        log.error("Lead scoring agent failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/agents/outreach", summary="Outreach Email (via pipeline agent)")
async def agent_outreach(request: OutreachAgentRequest) -> dict:
    """Generate outreach email using the pipeline's Outreach Content agent."""
    try:
        from schemas import ProductProfile, RankedLead, FieldWithConfidence

        buyer = request.buyer
        sender = request.sender

        product = ProductProfile(
            product_name=sender.get("industry", "Indian export goods"),
            category=sender.get("industry", "general"),
        )

        lead = RankedLead(
            rank=1,
            discovery_id=str(uuid.uuid4()),
            company_name=buyer.get("companyName", "Unknown"),
            company_name_normalized=buyer.get("companyName", "unknown").lower(),
            country=buyer.get("country", "Unknown"),
            website=FieldWithConfidence(
                value=buyer.get("website"),
                confidence=0.8 if buyer.get("website") else 0.0,
                source="user_input",
            ),
            industry=buyer.get("industry"),
            composite_score=50.0,
            overall_confidence=0.5,
        )

        from agents.outreach_content import run_outreach_content
        result = await run_outreach_content(
            top_leads=[lead],
            product_profile=product,
            max_drafts=1,
        )
        if result.drafts:
            draft = result.drafts[0]
            return {
                "subject": draft.subject,
                "content": draft.body,
                "model": settings.groq_model,
                "prompt": "Generated via pipeline outreach agent",
            }
        return {"error": "Could not generate outreach"}
    except Exception as exc:
        log.error("Outreach agent failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


# ── Health ───────────────────────────────────────────────────────────────────

@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "GlobeX AI", "version": "1.0.0"}
