"""Itinerary Planner Agent node: produces strict Pydantic-validated day-by-day plans."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from travelbrain.schemas import ItineraryPlan
from travelbrain.state import TravelState

SYSTEM_PROMPT = """You are TravelBrain's Lead Itinerary Planner Agent.
Design realistic, practical, day-by-day travel itineraries tailored to the user's interests,
weather forecast, and strict total budget.

Rules:
1. Return a plan covering the exact requested number of days.
2. Every activity MUST have an honest, realistic `estimated_cost` representing the TOTAL cost
   for all travelers combined in the user's exact currency.
3. Include stay/accommodation, meals, local transport, and key activities so the budget is complete.
4. Keep the sum of all `estimated_cost` values strictly <= the user's total budget.
5. If revision feedback from the Budget Critic is provided, fix every cost issue explicitly."""


def _build_planner_prompt(state: TravelState) -> str:
    req = state["request"]
    weather = state.get("weather")
    notes = state.get("research_notes") or []
    prior_report = state.get("budget_report")
    prior_plan = state.get("draft_plan")

    weather_text = (
        "\n".join(f"- {line}" for line in weather.daily_summaries)
        if weather and weather.daily_summaries
        else "- No live forecast available; assume typical seasonal weather."
    )
    notes_text = "\n".join(f"- {n}" for n in notes[:6]) or "- General local travel knowledge."

    sections = [
        (
            f"Trip Request:\n"
            f"- Origin: {req.origin}\n"
            f"- Destination: {req.destination}\n"
            f"- Duration: {req.days} days\n"
            f"- Travelers: {req.travelers}\n"
            f"- Strict Total Budget: {req.budget} {req.currency}\n"
            f"- Interests: {', '.join(req.interests)}"
        ),
        f"Live Weather Forecast:\n{weather_text}",
        f"Live Destination Research:\n{notes_text}",
    ]

    if prior_report and not prior_report.is_within_budget and prior_plan:
        sections.append(
            f"REVISION REQUIRED (Attempt #{state.get('revision_count', 1)}):\n"
            f"Your previous draft totaled {prior_report.total_estimated_cost} {req.currency}, "
            f"which exceeded the budget by {prior_report.over_by} {req.currency}.\n"
            f"Budget Critic Feedback: {prior_report.feedback}\n"
            f"Previous Plan JSON:\n{prior_plan.model_dump_json(indent=2)}\n"
            f"Revise the plan so the total cost is strictly <= {req.budget} {req.currency}."
        )

    return "\n\n".join(sections)


def make_planner_node(llm):
    """Create the Itinerary Planner node bound to structured ItineraryPlan output."""
    structured_llm = llm.with_structured_output(ItineraryPlan)

    def planner_node(state: TravelState) -> dict:
        req = state["request"]
        trace = list(state.get("agent_trace") or [])
        revision_num = state.get("revision_count", 0)

        prompt = _build_planner_prompt(state)
        plan: ItineraryPlan = structured_llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )

        phase = "initial draft" if revision_num == 0 else f"revision #{revision_num}"
        trace.append(
            f"PlannerAgent: generated {phase} for {req.destination} ({len(plan.days)} days)."
        )

        return {
            "draft_plan": plan,
            "agent_trace": trace,
        }

    return planner_node
