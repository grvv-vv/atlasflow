"""Live currency exchange rate tool using the free Frankfurter ECB API (no API key)."""

from __future__ import annotations

import httpx

from travelbrain.schemas import CurrencyRate

FRANKFURTER_URL = "https://api.frankfurter.app/latest"


def convert_currency(
    amount: float,
    base_currency: str,
    target_currency: str = "USD",
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> CurrencyRate:
    """Convert an amount between two ISO 4217 currencies using live Frankfurter rates."""
    base = base_currency.strip().upper()
    target = target_currency.strip().upper()

    if base == target:
        return CurrencyRate(
            base=base,
            target=target,
            rate=1.0,
            converted_amount=round(amount, 2),
        )

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)

    try:
        resp = http.get(
            FRANKFURTER_URL,
            params={"amount": amount, "from": base, "to": target},
        )
        resp.raise_for_status()
        payload = resp.json()
        rates = payload.get("rates") or {}
        if target not in rates:
            return CurrencyRate(
                base=base,
                target=target,
                error=f"Currency '{target}' not found in Frankfurter response.",
            )

        converted = float(rates[target])
        rate = round(converted / amount, 6) if amount else None
        return CurrencyRate(
            base=base,
            target=target,
            rate=rate,
            converted_amount=round(converted, 2),
            date=payload.get("date"),
        )
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        return CurrencyRate(
            base=base,
            target=target,
            error=f"Currency conversion failed: {exc}",
        )
    finally:
        if owns_client:
            http.close()
