"""FastAPI backend exposing synchronous and streaming multi-agent trip planning endpoints."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Generator
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from travelbrain.config import get_settings
from travelbrain.graph import build_travel_graph
from travelbrain.schemas import (
    BudgetReport,
    CurrencyRate,
    ItineraryPlan,
    TripRequest,
    WeatherForecast,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AtlasFlow Multi-Agent AI API",
    version="0.2.0",
    description="LangGraph multi-agent travel planner with parallel live tools and deterministic budget & feasibility critic loop.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlanResponse(BaseModel):
    """Structured API response returned by POST /plan."""

    plan: ItineraryPlan
    budget_report: BudgetReport
    weather: WeatherForecast | None = None
    fx_to_usd: CurrencyRate | None = None
    revision_count: int
    agent_trace: list[str]
    latency_ms: int


def get_compiled_graph():
    """FastAPI dependency returning the compiled LangGraph workflow (overridable in tests)."""
    try:
        return build_travel_graph()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health_check() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "service": "atlasflow-api",
        "llm_provider": settings.llm_provider,
    }


@app.post("/plan", response_model=PlanResponse)
def create_trip_plan(
    request: TripRequest,
    graph: Annotated[Any, Depends(get_compiled_graph)],
) -> PlanResponse:
    """Execute the full Researcher -> Planner -> Budget Critic workflow."""
    settings = get_settings()
    started = time.perf_counter()

    initial_state = {
        "request": request,
        "revision_count": 0,
        "max_revisions": settings.max_revisions,
        "agent_trace": [],
    }
    try:
        result = graph.invoke(initial_state)
    except Exception as exc:
        logger.exception("AtlasFlow graph execution failed")
        raise HTTPException(
            status_code=500,
            detail="Trip planning workflow failed. Verify LLM configuration and retry.",
        ) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return PlanResponse(
        plan=result["draft_plan"],
        budget_report=result["budget_report"],
        weather=result.get("weather"),
        fx_to_usd=result.get("fx_to_usd"),
        revision_count=result.get("revision_count", 0),
        agent_trace=result.get("agent_trace") or [],
        latency_ms=elapsed_ms,
    )


@app.post("/plan/stream")
def stream_trip_plan(
    request: TripRequest,
    graph: Annotated[Any, Depends(get_compiled_graph)],
) -> StreamingResponse:
    """Stream each LangGraph agent node update via Server-Sent Events (SSE)."""
    settings = get_settings()
    initial_state = {
        "request": request,
        "revision_count": 0,
        "max_revisions": settings.max_revisions,
        "agent_trace": [],
    }

    def event_generator() -> Generator[str, None, None]:
        for event in graph.stream(initial_state, stream_mode="updates"):
            for node_name, update in event.items():
                payload = {
                    "node": node_name,
                    "trace": update.get("agent_trace", [])[-1:] if isinstance(update, dict) else [],
                }
                if isinstance(update, dict) and "budget_report" in update:
                    payload["budget_report"] = update["budget_report"].model_dump()
                if isinstance(update, dict) and "draft_plan" in update:
                    payload["plan"] = update["draft_plan"].model_dump()
                yield f"data: {json.dumps(payload)}\n\n"
        yield "data: {\"event\": \"done\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
