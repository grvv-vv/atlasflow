"""LangGraph StateGraph orchestrating Researcher -> Planner -> Budget Critic with cyclic loop."""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from travelbrain.agents.budget_critic import make_budget_critic_node
from travelbrain.agents.planner import make_planner_node
from travelbrain.agents.researcher import make_researcher_node
from travelbrain.config import get_llm, get_settings
from travelbrain.schemas import TripRequest
from travelbrain.state import TravelState


def route_after_budget(state: TravelState) -> Literal["revise", "done"]:
    """Route back to Planner if over budget and revision cap not reached; otherwise finish."""
    report = state.get("budget_report")
    if report is None or report.is_within_budget:
        return "done"

    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)
    if revisions <= max_revisions:
        return "revise"
    return "done"


def build_travel_graph(
    llm=None,
    weather_fn=None,
    currency_fn=None,
    search_fn=None,
):
    """Compile and return the TravelBrain LangGraph multi-agent workflow."""
    model = llm or get_llm()

    researcher_kwargs = {}
    if weather_fn is not None:
        researcher_kwargs["weather_fn"] = weather_fn
    if currency_fn is not None:
        researcher_kwargs["currency_fn"] = currency_fn
    if search_fn is not None:
        researcher_kwargs["search_fn"] = search_fn

    builder = StateGraph(TravelState)
    builder.add_node("researcher", make_researcher_node(**researcher_kwargs))
    builder.add_node("planner", make_planner_node(model))
    builder.add_node("budget_critic", make_budget_critic_node())

    builder.add_edge(START, "researcher")
    builder.add_edge("researcher", "planner")
    builder.add_edge("planner", "budget_critic")
    builder.add_conditional_edges(
        "budget_critic",
        route_after_budget,
        {
            "revise": "planner",
            "done": END,
        },
    )
    return builder.compile()


def plan_trip(request: TripRequest, llm=None, max_revisions: int | None = None) -> TravelState:
    """Run the end-to-end multi-agent trip planner and return final state."""
    settings = get_settings()
    graph = build_travel_graph(llm=llm)
    initial_state: TravelState = {
        "request": request,
        "revision_count": 0,
        "max_revisions": settings.max_revisions if max_revisions is None else max_revisions,
        "agent_trace": [],
    }
    return graph.invoke(initial_state)
