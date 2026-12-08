"""Research Agent node: concurrently gathers live weather, FX rate, and destination snippets."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from travelbrain.schemas import CurrencyRate, WeatherForecast
from travelbrain.state import TravelState
from travelbrain.tools.currency import convert_currency
from travelbrain.tools.search import search_destination_info
from travelbrain.tools.weather import fetch_weather_forecast


def make_researcher_node(
    weather_fn: Callable[..., WeatherForecast] = fetch_weather_forecast,
    currency_fn: Callable[..., CurrencyRate] = convert_currency,
    search_fn: Callable[..., list[str]] = search_destination_info,
):
    """Create the Researcher node executing external tools in parallel for lower latency."""

    def researcher_node(state: TravelState) -> dict:
        req = state["request"]
        trace = list(state.get("agent_trace") or [])

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_weather = pool.submit(weather_fn, req.destination, days=req.days)
            f_fx = pool.submit(currency_fn, req.budget, req.currency, "USD")
            f_search = pool.submit(search_fn, req.destination, interests=req.interests)

            weather = f_weather.result()
            fx_to_usd = f_fx.result()
            notes = f_search.result()

        weather_status = (
            f"{len(weather.daily_summaries)} forecast days"
            if weather.daily_summaries
            else f"fallback ({weather.error or 'unavailable'})"
        )
        fx_status = (
            f"{req.budget} {req.currency} ~= {fx_to_usd.converted_amount} USD"
            if fx_to_usd.converted_amount is not None
            else "FX unavailable"
        )
        trace.append(
            f"ResearchAgent (parallel): gathered {len(notes)} travel snippets, {weather_status}, {fx_status}."
        )

        return {
            "weather": weather,
            "fx_to_usd": fx_to_usd,
            "research_notes": notes,
            "agent_trace": trace,
        }

    return researcher_node
