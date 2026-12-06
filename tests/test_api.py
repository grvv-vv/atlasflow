"""Unit tests for FastAPI routes, OpenAPI contract, and multi-agent /plan handler."""

from __future__ import annotations

from api.main import app, create_trip_plan, health_check
from tests.test_graph import (
    FakeStructuredLLM,
    _fake_currency,
    _fake_search,
    _fake_weather,
    _make_plan,
)
from travelbrain.graph import build_travel_graph
from travelbrain.schemas import TripRequest


def test_openapi_registers_core_endpoints():
    schema = app.openapi()
    paths = schema["paths"]
    assert "/health" in paths
    assert "/plan" in paths
    assert "/plan/stream" in paths


def test_health_endpoint_returns_ok():
    data = health_check()
    assert data["status"] == "ok"
    assert data["service"] == "travelbrain-api"


def test_plan_endpoint_executes_multi_agent_graph_and_returns_valid_json():
    fake_llm = FakeStructuredLLM(
        [
            _make_plan(stay_cost=15000, food_cost=4000, activity_cost=3000),  # over 18k -> revise
            _make_plan(stay_cost=8000, food_cost=4000, activity_cost=3500),  # 15.5k -> approved
        ]
    )
    mock_graph = build_travel_graph(
        llm=fake_llm,
        weather_fn=_fake_weather,
        currency_fn=_fake_currency,
        search_fn=_fake_search,
    )

    req = TripRequest(
        origin="Lucknow",
        destination="Manali",
        days=2,
        travelers=2,
        budget=18000,
        currency="INR",
        interests=["nature", "cafes"],
    )
    body = create_trip_plan(req, graph=mock_graph)

    assert body.revision_count == 1
    assert body.budget_report.is_within_budget is True
    assert body.budget_report.total_estimated_cost == 15500.0
    assert len(body.agent_trace) == 5
