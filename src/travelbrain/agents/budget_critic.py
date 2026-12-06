"""Deterministic Budget & Feasibility Critic Agent (Python arithmetic, zero LLM math)."""

from __future__ import annotations

from travelbrain.schemas import BudgetReport, ItineraryPlan, TripRequest
from travelbrain.state import TravelState


def audit_budget(request: TripRequest, plan: ItineraryPlan) -> BudgetReport:
    """Compute exact total cost and category breakdown using deterministic Python math."""
    category_totals: dict[str, float] = {}
    expensive_items: list[tuple[float, int, str, str]] = []

    for day in plan.days:
        for item in day.activities:
            cost = round(float(item.estimated_cost), 2)
            category_totals[item.category] = round(category_totals.get(item.category, 0.0) + cost, 2)
            expensive_items.append((cost, day.day_number, item.title, item.category))

    total_cost = round(sum(category_totals.values()), 2)
    user_budget = round(float(request.budget), 2)
    over_by = round(max(0.0, total_cost - user_budget), 2)
    is_within = total_cost <= user_budget

    if is_within:
        remaining = round(user_budget - total_cost, 2)
        feedback = (
            f"Approved: total estimated cost {total_cost} {request.currency} fits within "
            f"budget ({remaining} {request.currency} buffer remaining)."
        )
    else:
        expensive_items.sort(key=lambda entry: entry[0], reverse=True)
        top_drivers = ", ".join(
            f"Day {day_num} '{title}' ({cost} {request.currency}, {cat})"
            for cost, day_num, title, cat in expensive_items[:3]
        )
        feedback = (
            f"Over budget by {over_by} {request.currency}. Reduce spending on highest-cost items: "
            f"{top_drivers}. Prefer budget stays, public transit, and free local attractions."
        )

    return BudgetReport(
        currency=request.currency,
        user_budget=user_budget,
        total_estimated_cost=total_cost,
        is_within_budget=is_within,
        over_by=over_by,
        category_breakdown=category_totals,
        feedback=feedback,
    )


def make_budget_critic_node():
    """Create the deterministic Budget Critic node."""

    def budget_critic_node(state: TravelState) -> dict:
        req = state["request"]
        plan = state["draft_plan"]
        trace = list(state.get("agent_trace") or [])
        revisions = state.get("revision_count", 0)

        report = audit_budget(req, plan)

        if report.is_within_budget:
            trace.append(
                f"BudgetCritic: APPROVED ({report.total_estimated_cost}/{report.user_budget} "
                f"{report.currency})."
            )
            next_revisions = revisions
        else:
            next_revisions = revisions + 1
            trace.append(
                f"BudgetCritic: REJECTED — over by {report.over_by} {report.currency} "
                f"(triggering revision #{next_revisions})."
            )

        return {
            "budget_report": report,
            "revision_count": next_revisions,
            "agent_trace": trace,
        }

    return budget_critic_node
