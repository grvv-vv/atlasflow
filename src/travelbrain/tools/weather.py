"""Live weather forecast tool using the free Open-Meteo Geocoding + Forecast APIs (no API key)."""

from __future__ import annotations

import httpx

from travelbrain.schemas import WeatherForecast

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_weather_forecast(
    destination: str,
    days: int = 5,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> WeatherForecast:
    """Fetch a live multi-day weather forecast for a destination city."""
    forecast_days = max(1, min(days, 14))
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)

    try:
        geo_resp = http.get(
            GEOCODING_URL,
            params={"name": destination, "count": 1, "language": "en", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            return WeatherForecast(
                destination=destination,
                error=f"Could not geocode destination '{destination}'.",
            )

        lat = float(results[0]["latitude"])
        lon = float(results[0]["longitude"])

        fc_resp = http.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": forecast_days,
                "timezone": "auto",
            },
        )
        fc_resp.raise_for_status()
        daily = fc_resp.json().get("daily") or {}

        dates = daily.get("time") or []
        tmax = daily.get("temperature_2m_max") or []
        tmin = daily.get("temperature_2m_min") or []
        rain = daily.get("precipitation_probability_max") or []

        summaries: list[str] = []
        for idx, date_str in enumerate(dates):
            hi = tmax[idx] if idx < len(tmax) else "N/A"
            lo = tmin[idx] if idx < len(tmin) else "N/A"
            pr = rain[idx] if idx < len(rain) else "N/A"
            summaries.append(f"{date_str}: {lo}°C to {hi}°C, max rain chance {pr}%")

        return WeatherForecast(
            destination=destination,
            latitude=lat,
            longitude=lon,
            daily_summaries=summaries,
        )
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        return WeatherForecast(
            destination=destination,
            error=f"Weather lookup failed: {exc}",
        )
    finally:
        if owns_client:
            http.close()
