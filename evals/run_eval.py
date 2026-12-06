"""Automated evaluation benchmark measuring schema validity, budget adherence, revisions, and latency."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from travelbrain.graph import build_travel_graph
from travelbrain.schemas import (
    ActivityItem,
    CurrencyRate,
    DayPlan,
    ItineraryPlan,
    TripRequest,
    WeatherForecast,
)

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "test_cases.json"
RESULTS_JSON = EVAL_DIR / "results.json"
RESULTS_MD = EVAL_DIR / "results.md"


class _DryRunLLM:
    """Offline simulator to verify evaluation pipeline mechanics without burning LLM quota."""

    def __init__(self, req: TripRequest, initially_over: bool):
        self._req = req
        self._initially_over = initially_over
        self._calls = 0

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        self._calls += 1
        multiplier = 1.18 if (self._initially_over and self._calls == 1) else 0.90
        per_day = round((self._req.budget * multiplier) / self._req.days, 2)
        days = [
            DayPlan(
                day_number=d,
                theme=f"Day {d} in {self._req.destination}",
                activities=[
                    ActivityItem(
                        time_slot="stay",
                        title="Central Stay",
                        description="Budget stay.",
                        estimated_cost=round(per_day * 0.5, 2),
                        category="stay",
                    ),
                    ActivityItem(
                        time_slot="afternoon",
                        title="Local Sightseeing & Food",
                        description="Curated itinerary block.",
                        estimated_cost=round(per_day * 0.5, 2),
                        category="activity",
                    ),
                ],
            )
            for d in range(1, self._req.days + 1)
        ]
        return ItineraryPlan(
            destination=self._req.destination,
            currency=self._req.currency,
            summary=f"{self._req.days}-day plan for {self._req.destination}.",
            days=days,
        )


def run_benchmark(mode: str = "live", limit: int | None = None) -> dict:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    rows = []
    latencies_ms = []
    schema_valid = 0
    first_pass_compliant = 0
    final_compliant = 0
    revisions_list = []

    live_graph = build_travel_graph() if mode == "live" else None

    for idx, case in enumerate(cases):
        req = TripRequest(**{k: v for k, v in case.items() if k != "id"})
        started = time.perf_counter()

        if mode == "mock":
            # Simulate 50% of initial drafts exceeding budget before critic loop fixes them
            fake_llm = _DryRunLLM(req, initially_over=(idx % 2 == 0))
            graph = build_travel_graph(
                llm=fake_llm,
                weather_fn=lambda dest, days=3: WeatherForecast(destination=dest, daily_summaries=["Clear"]),
                currency_fn=lambda amt, base, target="USD": CurrencyRate(base=base, target=target, rate=1.0, converted_amount=amt),
                search_fn=lambda dest, interests=None: [f"{dest} local guide"],
            )
        else:
            graph = live_graph

        try:
            state = graph.invoke(
                {"request": req, "revision_count": 0, "max_revisions": 2, "agent_trace": []}
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            latencies_ms.append(elapsed_ms)

            report = state["budget_report"]
            revs = state.get("revision_count", 0)
            schema_valid += 1
            revisions_list.append(revs)
            if revs == 0 and report.is_within_budget:
                first_pass_compliant += 1
            if report.is_within_budget:
                final_compliant += 1

            rows.append(
                {
                    "id": case["id"],
                    "destination": req.destination,
                    "budget": f"{req.budget} {req.currency}",
                    "final_cost": f"{report.total_estimated_cost} {report.currency}",
                    "within_budget": report.is_within_budget,
                    "revisions": revs,
                    "latency_ms": elapsed_ms,
                }
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            rows.append({"id": case["id"], "destination": req.destination, "error": str(exc)})

    total = len(cases)
    summary = {
        "mode": mode,
        "total_cases": total,
        "schema_pass_rate_pct": round(100.0 * schema_valid / total, 1) if total else 0.0,
        "first_pass_budget_compliance_pct": round(100.0 * first_pass_compliant / total, 1) if total else 0.0,
        "final_budget_compliance_pct": round(100.0 * final_compliant / total, 1) if total else 0.0,
        "avg_revisions": round(statistics.mean(revisions_list), 2) if revisions_list else 0.0,
        "p50_latency_ms": int(statistics.median(latencies_ms)) if latencies_ms else 0,
        "cases": rows,
    }

    RESULTS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# TravelBrain Benchmark Results (`mode={mode}`)",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Test Cases | {summary['total_cases']} |",
        f"| Pydantic Schema Pass Rate | {summary['schema_pass_rate_pct']}% |",
        f"| Single-Pass Budget Compliance | {summary['first_pass_budget_compliance_pct']}% |",
        f"| Final Budget Compliance (After Critic Loop) | {summary['final_budget_compliance_pct']}% |",
        f"| Average Critic Revision Loops | {summary['avg_revisions']} |",
        f"| Median (p50) Latency | {summary['p50_latency_ms']} ms |",
        "",
    ]
    RESULTS_MD.write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TravelBrain evaluation benchmark.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    result = run_benchmark(mode=args.mode, limit=args.limit)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
