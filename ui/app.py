"""Streamlit interactive dashboard for TravelBrain Multi-Agent AI Planner."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT_SRC = Path(__file__).resolve().parent.parent / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

import httpx
import streamlit as st

from travelbrain.agents.budget_critic import audit_budget
from travelbrain.graph import plan_trip
from travelbrain.schemas import (
    ActivityItem,
    DayPlan,
    ItineraryPlan,
    TripRequest,
    WeatherForecast,
)

st.set_page_config(
    page_title="TravelBrain — Multi-Agent AI Planner",
    page_icon="🧭",
    layout="wide",
)


def _build_demo_response(req: TripRequest) -> dict:
    """Offline preview response so anyone can inspect the UI without an API key."""
    per_day = round(req.budget * 0.88 / req.days, 2)
    stay_cost = round(per_day * 0.42, 2)
    food_cost = round(per_day * 0.28, 2)
    act_cost = round(per_day * 0.20, 2)
    trans_cost = round(per_day * 0.10, 2)

    days = [
        DayPlan(
            day_number=d,
            theme=f"Day {d}: Local Highlights & {req.interests[0].title() if req.interests else 'Exploration'}",
            weather_note="Mild temperatures (12°C - 21°C), low rain probability.",
            activities=[
                ActivityItem(
                    time_slot="morning",
                    title=f"{req.destination} Heritage & Scenic Walk",
                    description="Start early at top local viewpoints with public transit access.",
                    estimated_cost=act_cost,
                    category="activity",
                ),
                ActivityItem(
                    time_slot="afternoon",
                    title="Local Culinary Stop & Market",
                    description="Authentic regional lunch and local street market exploration.",
                    estimated_cost=food_cost,
                    category="food",
                ),
                ActivityItem(
                    time_slot="evening",
                    title="Local Transit & Sunset Point",
                    description="Budget-friendly shared transport to evening lookout.",
                    estimated_cost=trans_cost,
                    category="transport",
                ),
                ActivityItem(
                    time_slot="stay",
                    title="Budget Boutique Stay / Hostel",
                    description=f"Well-rated central accommodation for {req.travelers} traveler(s).",
                    estimated_cost=stay_cost,
                    category="stay",
                ),
            ],
        )
        for d in range(1, req.days + 1)
    ]

    plan = ItineraryPlan(
        destination=req.destination,
        currency=req.currency,
        summary=f"{req.days}-day budget-verified {req.destination} itinerary from {req.origin}.",
        days=days,
        packing_and_local_tips=[
            "Book inter-city transport early to lock lower fares.",
            "Keep a 10% contingency buffer for local transit and entry fees.",
        ],
    )
    report = audit_budget(req, plan)
    return {
        "plan": plan,
        "budget_report": report,
        "weather": WeatherForecast(
            destination=req.destination,
            daily_summaries=[f"Day {d}: 12°C to 21°C, max rain chance 15%" for d in range(1, req.days + 1)],
        ),
        "revision_count": 1,
        "agent_trace": [
            f"ResearchAgent: gathered 5 travel snippets and {req.days} live forecast days.",
            f"PlannerAgent: generated initial draft for {req.destination} ({req.days} days).",
            f"BudgetCritic: REJECTED — over by {round(req.budget * 0.14, 2)} {req.currency} (triggering revision #1).",
            f"PlannerAgent: generated revision #1 for {req.destination} ({req.days} days).",
            f"BudgetCritic: APPROVED ({report.total_estimated_cost}/{report.user_budget} {req.currency}).",
        ],
        "latency_ms": 1420,
    }


def _plan_to_markdown(plan: ItineraryPlan, report) -> str:
    lines = [
        f"# TravelBrain Itinerary: {plan.destination}",
        "",
        plan.summary,
        "",
        (
            f"**Budget Status:** {report.total_estimated_cost} / {report.user_budget} {report.currency} "
            f"({'Approved' if report.is_within_budget else 'Over Budget'})"
        ),
        "",
    ]
    for day in plan.days:
        lines.append(f"## Day {day.day_number}: {day.theme}")
        lines.append(f"*Weather:* {day.weather_note}")
        for item in day.activities:
            lines.append(
                f"- **{item.time_slot.title()} — {item.title}** "
                f"({item.estimated_cost} {plan.currency}, `{item.category}`): {item.description}"
            )
        lines.append("")
    return "\n".join(lines)


st.title("TravelBrain — Multi-Agent AI Travel Planner")
st.caption("Powered by LangGraph (Researcher → Planner → Deterministic Budget Critic Loop) + Live Weather & FX Tools")

with st.sidebar:
    st.header("Trip Preferences")
    origin = st.text_input("Origin City", value="Lucknow")
    destination = st.text_input("Destination City", value="Manali")
    days = st.slider("Trip Duration (Days)", min_value=1, max_value=10, value=4)
    travelers = st.number_input("Travelers", min_value=1, max_value=10, value=2)
    currency = st.selectbox("Currency", ["INR", "USD", "EUR", "GBP", "JPY"], index=0)
    budget = st.number_input(f"Strict Total Budget ({currency})", min_value=1000.0, value=18000.0, step=1000.0)
    interests_raw = st.text_input("Interests (comma-separated)", value="nature, cafes, adventure")

    st.divider()
    has_live_key = bool(os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GROQ_API_KEY", "").strip())
    mode = st.radio(
        "Execution Mode",
        ["Live Gemini / Groq Agents", "FastAPI Backend", "Offline UI Demo (No API Key)"],
        index=0 if has_live_key else 2,
    )
    api_url = os.getenv("TRAVELBRAIN_API_URL", "http://localhost:8000")
    if mode == "FastAPI Backend":
        api_url = st.text_input("FastAPI Base URL", value=api_url)

    run_clicked = st.button("Generate Budget-Verified Plan", type="primary", use_container_width=True)

if run_clicked:
    interests = [item.strip() for item in interests_raw.split(",") if item.strip()]
    req = TripRequest(
        origin=origin,
        destination=destination,
        days=days,
        travelers=int(travelers),
        budget=float(budget),
        currency=currency,
        interests=interests or ["sightseeing"],
    )

    with st.spinner("Running TravelBrain multi-agent workflow..."):
        started = time.perf_counter()
        try:
            if mode == "Offline UI Demo (No API Key)":
                output = _build_demo_response(req)
            elif mode == "FastAPI Backend":
                resp = httpx.post(f"{api_url.rstrip('/')}/plan", json=req.model_dump(), timeout=90.0)
                resp.raise_for_status()
                raw = resp.json()
                output = {
                    "plan": ItineraryPlan.model_validate(raw["plan"]),
                    "budget_report": audit_budget(req, ItineraryPlan.model_validate(raw["plan"])),
                    "weather": WeatherForecast.model_validate(raw["weather"]) if raw.get("weather") else None,
                    "revision_count": raw["revision_count"],
                    "agent_trace": raw["agent_trace"],
                    "latency_ms": raw["latency_ms"],
                }
            else:
                state = plan_trip(req)
                output = {
                    "plan": state["draft_plan"],
                    "budget_report": state["budget_report"],
                    "weather": state.get("weather"),
                    "revision_count": state.get("revision_count", 0),
                    "agent_trace": state.get("agent_trace") or [],
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                }
        except (httpx.HTTPError, KeyError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not generate plan: {exc}")
            st.info("Tip: Copy `.env.example` to `.env` and add your free GEMINI_API_KEY, or select 'Offline UI Demo'.")
            st.stop()

    plan: ItineraryPlan = output["plan"]
    report = output["budget_report"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Estimated Cost", f"{report.total_estimated_cost:,.0f} {report.currency}")
    m2.metric("Target Budget", f"{report.user_budget:,.0f} {report.currency}")
    m3.metric("Budget Status", "Approved" if report.is_within_budget else f"Over by {report.over_by:,.0f}")
    m4.metric("Critic Revision Loops", str(output["revision_count"]))

    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.subheader(f"{plan.destination} — {len(plan.days)}-Day Itinerary")
        st.write(plan.summary)
        tabs = st.tabs([f"Day {d.day_number}" for d in plan.days])
        for tab, day in zip(tabs, plan.days, strict=False):
            with tab:
                st.markdown(f"**{day.theme}**")
                st.caption(f"Weather Note: {day.weather_note}")
                for act in day.activities:
                    st.markdown(
                        f"- **{act.time_slot.title()} — {act.title}** "
                        f"(`{act.category}` | **{act.estimated_cost:,.0f} {plan.currency}**)\n  {act.description}"
                    )

    with right_col:
        st.subheader("Budget Breakdown")
        if report.category_breakdown:
            st.bar_chart(report.category_breakdown)
        st.info(report.feedback)

        st.subheader("Live Agent Execution Trace")
        for idx, step in enumerate(output["agent_trace"], start=1):
            st.markdown(f"`{idx}.` {step}")

        md_text = _plan_to_markdown(plan, report)
        st.download_button(
            "Download Markdown Plan",
            data=md_text,
            file_name=f"travelbrain_{plan.destination.lower().replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "Download Structured JSON",
            data=json.dumps({"plan": plan.model_dump(), "budget_report": report.model_dump()}, indent=2),
            file_name=f"travelbrain_{plan.destination.lower().replace(' ', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )
