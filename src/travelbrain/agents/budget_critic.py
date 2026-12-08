"""Deterministic Budget & Feasibility Critic Agent (Python arithmetic + constraint enforcement)."""

from __future__ import annotations

from travelbrain.schemas import BudgetReport, ItineraryPlan, TripRequest
from travelbrain.state import TravelState


def audit_budget(request: TripRequest, plan: ItineraryPlan) -> BudgetReport:
    """
    Deterministically audit budget arithmetic AND structural feasibility:
      1. Exact day-count match (`len(plan.days) == request.days`)
      2. Exact currency match (`plan.currency == request.currency`)
      3. Anti-cheating sanity check (non-zero realistic costs; stay/food present on multi-day trips)
      4. Strict budget ceiling (`total_cost <= request.budget`)
    """
    category_totals: dict[str, float] = {}
    expensive_items: list[tuple[float, int, str, str]] = []
    feasibility_issues: list[str] = []

    for day in plan.days:
        for item in day.activities:
            cost = round(float(item.estimated_cost), 2)
            category_totals[item.category] = round(category_totals.get(item.category, 0.0) + cost, 2)
            expensive_items.append((cost, day.day_number, item.title, item.category))

    total_cost = round(sum(category_totals.values()), 2)
    user_budget = round(float(request.budget), 2)

    # 1. Currency mismatch check
    if plan.currency.strip().upper() != request.currency.strip().upper():
        feasibility_issues.append(
            f"Currency mismatch: plan used '{plan.currency}' instead of requested '{request.currency}'."
        )

    # 2. Exact day-count check
    if len(plan.days) != request.days:
        feasibility_issues.append(
            f"Day-count mismatch: generated {len(plan.days)} day(s) instead of requested {request.days} day(s)."
        )

    # 3. Anti-zero-cost cheating sanity check
    if total_cost <= 0.0:
        feasibility_issues.append(
            "Unrealistic zero-cost plan: include honest non-zero estimates for stay, food, and transit."
        )
    elif request.days >= 2 and category_totals.get("stay", 0.0) <= 0.0 and category_totals.get("food", 0.0) <= 0.0:
        feasibility_issues.append(
            "Incomplete multi-day budget: missing accommodation ('stay') and meal ('food') cost estimates."
        )

    over_by = round(max(0.0, total_cost - user_budget), 2)
    budget_ok = total_cost <= user_budget
    is_feasible = len(feasibility_issues) == 0
    approved = budget_ok and is_feasible

    feedback_parts: list[str] = []
    if feasibility_issues:
        feedback_parts.append("Feasibility issues: " + " ".join(feasibility_issues))

    if not budget_ok:
        expensive_items.sort(key=lambda entry: entry[0], reverse=True)
        top_drivers = ", ".join(
            f"Day {day_num} '{title}' ({cost} {request.currency}, {cat})"
            for cost, day_num, title, cat in expensive_items[:3]
        )
        feedback_parts.append(
            f"Over budget by {over_by} {request.currency}. Reduce spending on highest-cost items: "
            f"{top_drivers}. Prefer budget stays, public transit, and free local attractions."
        )

    if approved:
        remaining = round(user_budget - total_cost, 2)
        feedback = (
            f"Approved: {len(plan.days)}-day plan totals {total_cost} {request.currency} "
            f"({remaining} {request.currency} buffer remaining)."
        )
    else:
        feedback = " ".join(feedback_parts)

    return BudgetReport(
        currency=request.currency,
        user_budget=user_budget,
        total_estimated_cost=total_cost,
        is_within_budget=approved,
        is_feasible=is_feasible,
        feasibility_issues=feasibility_issues,
        over_by=over_by,
        category_breakdown=category_totals,
        feedback=feedback,
    )


def make_budget_critic_node():
    """Create the deterministic Budget & Feasibility Critic node."""

    def budget_critic_node(state: TravelState) -> dict:
        req = state["request"]
        plan = state["draft_plan"]
        trace = list(state.get("agent_trace") or [])
        revisions = state.get("revision_count", 0)

        report = audit_budget(req, plan)

        if report.is_within_budget:
            trace.append(
                f"BudgetCritic: APPROVED ({report.total_estimated_cost}/{report.user_budget} "
                f"{report.currency}, {len(plan.days)} days)."
            )
            next_revisions = revisions
        else:
            next_revisions = revisions + 1
            reason = (
                f"over by {report.over_by} {report.currency}"
                if report.over_by > 0
                else "; ".join(report.feasibility_issues)
            )
            trace.append(
                f"BudgetCritic: REJECTED — {reason} (triggering revision #{next_revisions})."
            )

        return {
            "budget_report": report,
            "revision_count": next_revisions,
            "agent_trace": trace,
        }

    return budget_critic_node
