"""Deterministic unit tests for weather, currency, and search tools (no internet required)."""

import httpx

from travelbrain.tools.currency import convert_currency
from travelbrain.tools.search import _fetch_wikipedia_summary
from travelbrain.tools.weather import fetch_weather_forecast


def test_fetch_weather_forecast_parses_open_meteo_response():
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={"results": [{"latitude": 32.2396, "longitude": 77.1887}]},
            )
        return httpx.Response(
            200,
            json={
                "daily": {
                    "time": ["2026-12-10", "2026-12-11"],
                    "temperature_2m_max": [12.5, 11.0],
                    "temperature_2m_min": [2.0, 1.2],
                    "precipitation_probability_max": [15, 40],
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_weather_forecast("Manali", days=2, client=client)

    assert result.error is None
    assert result.latitude == 32.2396
    assert len(result.daily_summaries) == 2
    assert "2026-12-10: 2.0°C to 12.5°C, max rain chance 15%" in result.daily_summaries[0]


def test_fetch_weather_forecast_handles_unknown_city():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_weather_forecast("NowhereLandXYZ", client=client)

    assert result.error is not None
    assert result.daily_summaries == []


def test_convert_currency_same_currency_skips_network():
    result = convert_currency(18000, "inr", "INR")
    assert result.error is None
    assert result.rate == 1.0
    assert result.converted_amount == 18000.0


def test_convert_currency_parses_frankfurter_response():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"amount": 18000, "base": "INR", "date": "2026-12-05", "rates": {"USD": 212.4}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = convert_currency(18000, "INR", "USD", client=client)

    assert result.error is None
    assert result.converted_amount == 212.4
    assert result.date == "2026-12-05"


def test_wikipedia_fallback_returns_summary():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"extract": "Manali is a high-altitude Himalayan resort town in Himachal Pradesh."},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    summary = _fetch_wikipedia_summary("Manali", client=client)

    assert summary is not None
    assert "Himalayan resort town" in summary
