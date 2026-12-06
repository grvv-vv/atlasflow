"""Unit tests for Pydantic v2 schemas and configuration validation."""

import pytest
from pydantic import ValidationError

from travelbrain.schemas import ActivityItem, DayPlan, ItineraryPlan, TripRequest


def test_trip_request_normalizes_currency_and_strips_cities():
    req = TripRequest(
        origin="  Lucknow ",
        destination=" Manali ",
        days=4,
        travelers=2,
        budget=18000,
        currency=" inr ",
        interests=["nature", "cafes"],
    )
    assert req.origin == "Lucknow"
    assert req.destination == "Manali"
    assert req.currency == "INR"


def test_trip_request_rejects_invalid_budget_or_days():
    with pytest.raises(ValidationError):
        TripRequest(origin="Lucknow", destination="Goa", days=0, budget=10000)

    with pytest.raises(ValidationError):
        TripRequest(origin="Lucknow", destination="Goa", days=3, budget=-500)


def test_itinerary_plan_validates_nested_day_and_activities():
    plan = ItineraryPlan(
        destination="Manali",
        currency="INR",
        summary="4-day budget mountain trip.",
        days=[
            DayPlan(
                day_number=1,
                theme="Old Manali & Cafes",
                activities=[
                    ActivityItem(
                        time_slot="morning",
                        title="Hadimba Devi Temple",
                        description="Explore cedar forest temple.",
                        estimated_cost=200.0,
                        category="activity",
                    )
                ],
            )
        ],
    )
    assert plan.days[0].activities[0].estimated_cost == 200.0
