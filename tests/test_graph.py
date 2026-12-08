"""Deterministic mocked-LLM tests for the TravelBrain LangGraph multi-agent workflow."""

from __future__ import annotations

from travelbrain.agents.budget_critic import audit_budget
from travelbrain.graph import build_travel_graph
from travelbrain.schemas import (
    ActivityItem,
    CurrencyRate,
    DayPlan,
    ItineraryPlan,
    TripRequest,
    WeatherForecast,
)


def _sample_request(budget: float = 15000.0) -> TripRequest:
    return TripRequest(
        origin="Lucknow",
        destination="Manali",
        days=2,
        travelers=2,
        budget=budget,
        currency="INR",
        interests=["nature", "cafes"],
    )


def _make_plan(stay_cost: float, food_cost: float, activity_cost: float) -> ItineraryPlan:
    return ItineraryPlan(
        destination="Manali",
        currency="INR",
        summary="2-day Himalayan getaway.",
        days=[
            DayPlan(
                day_number=1,
                theme="Old Manali",
                activities=[
                    ActivityItem(
                        time_slot="stay",
                        title="Mountain Lodge",
                        description="2-night stay in Old Manali.",
                        estimated_cost=stay_cost,
                        category="stay",
                    ),
                    ActivityItem(
                        time_slot="afternoon",
                        title="Local Cafe Lunch",
                        description="Traditional Himachali meal.",
                        estimated_cost=food_cost,
                        category="food",
                    ),
                ],
            ),
            DayPlan(
                day_number=2,
                theme="Solang Valley",
                activities=[
                    ActivityItem(
                        time_slot="morning",
                        title="Solang Valley Excursion",
                        description="Shared cab and valley sightseeing.",
                        estimated_cost=activity_cost,
                        category="activity",
                    ),
                ],
            ),
        ],
    )


class FakeStructuredLLM:
    """Deterministic stub mimicking llm.with_structured_output(ItineraryPlan)."""

    def __init__(self, responses: list[ItineraryPlan]):
        self._responses = list(responses)
        self.calls = 0

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def _fake_weather(destination: str, days: int = 2) -> WeatherForecast:
    return WeatherForecast(
        destination=destination,
        latitude=32.24,
        longitude=77.18,
        daily_summaries=[f"Day {i}: 4°C to 14°C, max rain chance 10%" for i in range(1, days + 1)],
    )


def _fake_currency(amount: float, base: str, target: str = "USD") -> CurrencyRate:
    return CurrencyRate(base=base, target=target, rate=0.012, converted_amount=round(amount * 0.012, 2))


def _fake_search(destination: str, interests=None) -> list[str]:
    return [f"{destination}: Hadimba Temple, Old Manali cafes, Solang Valley."]


def test_budget_critic_computes_exact_category_breakdown():
    req = _sample_request(budget=15000.0)
    plan = _make_plan(stay_cost=8000.0, food_cost=3000.0, activity_cost=2500.0)
    report = audit_budget(req, plan)

    assert report.is_within_budget is True
    assert report.total_estimated_cost == 13500.0
    assert report.over_by == 0.0
    assert report.category_breakdown == {"stay": 8000.0, "food": 3000.0, "activity": 2500.0}


def test_graph_happy_path_approves_within_budget_without_revision():
    fake_llm = FakeStructuredLLM([_make_plan(stay_cost=7000, food_cost=3000, activity_cost=2000)])
    graph = build_travel_graph(
        llm=fake_llm,
        weather_fn=_fake_weather,
        currency_fn=_fake_currency,
        search_fn=_fake_search,
    )

    result = graph.invoke(
        {"request": _sample_request(budget=15000), "revision_count": 0, "max_revisions": 2, "agent_trace": []}
    )

    assert fake_llm.calls == 1
    assert result["revision_count"] == 0
    assert result["budget_report"].is_within_budget is True
    assert len(result["agent_trace"]) == 3


def test_graph_triggers_budget_revision_loop_and_converges():
    over_budget_draft = _make_plan(stay_cost=14000, food_cost=4000, activity_cost=4000)  # 22,000 > 15,000
    fixed_draft = _make_plan(stay_cost=7500, food_cost=3500, activity_cost=3000)  # 14,000 <= 15,000

    fake_llm = FakeStructuredLLM([over_budget_draft, fixed_draft])
    graph = build_travel_graph(
        llm=fake_llm,
        weather_fn=_fake_weather,
        currency_fn=_fake_currency,
        search_fn=_fake_search,
    )

    result = graph.invoke(
        {"request": _sample_request(budget=15000), "revision_count": 0, "max_revisions": 2, "agent_trace": []}
    )

    assert fake_llm.calls == 2
    assert result["revision_count"] == 1
    assert result["budget_report"].is_within_budget is True
    assert result["budget_report"].total_estimated_cost == 14000.0
    assert any("REJECTED" in step for step in result["agent_trace"])
    assert any("APPROVED" in step for step in result["agent_trace"])


def test_graph_stops_at_max_revisions_without_infinite_loop():
    always_expensive = _make_plan(stay_cost=20000, food_cost=5000, activity_cost=5000)
    fake_llm = FakeStructuredLLM([always_expensive])
    graph = build_travel_graph(
        llm=fake_llm,
        weather_fn=_fake_weather,
        currency_fn=_fake_currency,
        search_fn=_fake_search,
    )

    result = graph.invoke(
        {"request": _sample_request(budget=10000), "revision_count": 0, "max_revisions": 2, "agent_trace": []}
    )

    # Initial attempt + 2 revisions = 3 planner calls total
    assert fake_llm.calls == 3
    assert result["budget_report"].is_within_budget is False


def test_budget_critic_rejects_day_count_currency_and_zero_cost_cheats():
    req = _sample_request(budget=15000.0)

    # 1-day plan for a 2-day request -> rejected
    one_day = ItineraryPlan(
        destination="Manali",
        currency="INR",
        summary="Too short",
        days=[
            DayPlan(
                day_number=1,
                theme="Only Day 1",
                activities=[
                    ActivityItem(time_slot="stay", title="Hotel", description="1 night", estimated_cost=3000, category="stay")
                ],
            )
        ],
    )
    rep_days = audit_budget(req, one_day)
    assert rep_days.is_within_budget is False
    assert rep_days.is_feasible is False
    assert any("Day-count mismatch" in msg for msg in rep_days.feasibility_issues)

    # USD plan for an INR request -> rejected
    usd_plan = _make_plan(stay_cost=200, food_cost=50, activity_cost=50).model_copy(update={"currency": "USD"})
    rep_fx = audit_budget(req, usd_plan)
    assert rep_fx.is_within_budget is False
    assert any("Currency mismatch" in msg for msg in rep_fx.feasibility_issues)

    # Zero-cost cheat -> rejected
    free_plan = _make_plan(stay_cost=0, food_cost=0, activity_cost=0)
    rep_free = audit_budget(req, free_plan)
    assert rep_free.is_within_budget is False
    assert any("zero-cost" in msg.lower() for msg in rep_free.feasibility_issues)


def test_itinerary_plan_rejects_duplicate_day_numbers():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ItineraryPlan(
            destination="Manali",
            currency="INR",
            summary="Duplicate day numbers",
            days=[
                DayPlan(
                    day_number=1,
                    theme="Day 1",
                    activities=[ActivityItem(time_slot="stay", title="Stay", description="Night", estimated_cost=2000, category="stay")],
                ),
                DayPlan(
                    day_number=1,
                    theme="Duplicate Day 1",
                    activities=[ActivityItem(time_slot="stay", title="Stay", description="Night", estimated_cost=2000, category="stay")],
                ),
            ],
        )
