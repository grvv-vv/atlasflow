"""Shared LangGraph state definition passed across all TravelBrain agent nodes."""

from __future__ import annotations

from typing import TypedDict

from travelbrain.schemas import (
    BudgetReport,
    CurrencyRate,
    ItineraryPlan,
    TripRequest,
    WeatherForecast,
)


class TravelState(TypedDict, total=False):
    """Typed state flowing through Researcher -> Planner -> Budget Critic."""

    request: TripRequest
    weather: WeatherForecast
    fx_to_usd: CurrencyRate
    research_notes: list[str]
    draft_plan: ItineraryPlan
    budget_report: BudgetReport
    revision_count: int
    max_revisions: int
    agent_trace: list[str]
