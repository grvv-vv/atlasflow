"""Strict Pydantic v2 schemas for TravelBrain requests, itineraries, and budget audits."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ActivityCategory = Literal["stay", "food", "transport", "activity", "misc"]
TimeSlot = Literal["morning", "afternoon", "evening", "stay"]


class TripRequest(BaseModel):
    """Validated user input for planning a trip."""

    origin: str = Field(..., min_length=2, description="Starting city, e.g., Lucknow")
    destination: str = Field(..., min_length=2, description="Target city, e.g., Manali")
    days: int = Field(..., ge=1, le=14, description="Number of trip days (1-14)")
    travelers: int = Field(default=1, ge=1, le=20, description="Total number of travelers")
    budget: float = Field(..., gt=0, description="Total budget in the chosen currency")
    currency: str = Field(default="INR", min_length=3, max_length=3, description="ISO 4217 code")
    interests: list[str] = Field(
        default_factory=lambda: ["sightseeing", "local food"],
        description="Traveler interests",
    )

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("origin", "destination", mode="before")
    @classmethod
    def strip_city(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip()
        return value


class ActivityItem(BaseModel):
    """A single scheduled item with an explicit numeric cost estimate."""

    time_slot: TimeSlot
    title: str = Field(..., min_length=2)
    description: str = Field(..., min_length=4)
    estimated_cost: float = Field(..., ge=0, description="Total cost for all travelers")
    category: ActivityCategory


class DayPlan(BaseModel):
    """Structured schedule for one day of the itinerary."""

    day_number: int = Field(..., ge=1)
    theme: str = Field(..., min_length=2)
    weather_note: str = Field(default="Check local forecast before heading out.")
    activities: list[ActivityItem] = Field(..., min_length=1)


class ItineraryPlan(BaseModel):
    """Complete multi-day structured trip plan returned by the Planner Agent."""

    destination: str
    currency: str
    summary: str
    days: list[DayPlan] = Field(..., min_length=1)
    packing_and_local_tips: list[str] = Field(default_factory=list)

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_plan_currency(cls, value: str) -> str:
        return value.strip().upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_sequential_days(self) -> ItineraryPlan:
        numbers = [d.day_number for d in self.days]
        expected = list(range(1, len(self.days) + 1))
        if numbers != expected:
            raise ValueError(f"Day numbers must be strictly sequential {expected}, got {numbers}.")
        return self


class BudgetReport(BaseModel):
    """Deterministic Python budget & feasibility audit produced by the Budget Critic Agent."""

    currency: str
    user_budget: float
    total_estimated_cost: float
    is_within_budget: bool
    is_feasible: bool = True
    feasibility_issues: list[str] = Field(default_factory=list)
    over_by: float = Field(default=0.0, ge=0.0)
    category_breakdown: dict[str, float] = Field(default_factory=dict)
    feedback: str = Field(default="")


class WeatherForecast(BaseModel):
    """Structured weather output returned by the Open-Meteo tool."""

    destination: str
    latitude: float | None = None
    longitude: float | None = None
    daily_summaries: list[str] = Field(default_factory=list)
    source: str = "open-meteo"
    error: str | None = None


class CurrencyRate(BaseModel):
    """Structured live exchange rate returned by the Frankfurter tool."""

    base: str
    target: str
    rate: float | None = None
    converted_amount: float | None = None
    date: str | None = None
    source: str = "frankfurter"
    error: str | None = None
