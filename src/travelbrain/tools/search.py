"""Live destination research tool using DuckDuckGo search with Wikipedia REST fallback (no API key)."""

from __future__ import annotations

import logging
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)
WIKIPEDIA_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


def _fetch_wikipedia_summary(
    destination: str,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> str | None:
    """Fetch a concise destination overview from Wikipedia as a reliable zero-key fallback."""
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        url = WIKIPEDIA_SUMMARY_URL.format(title=quote(destination.strip().replace(" ", "_")))
        resp = http.get(url, headers={"User-Agent": "TravelBrain/0.1 (student-project)"})
        if resp.status_code != 200:
            return None
        extract = (resp.json().get("extract") or "").strip()
        return f"Wikipedia Overview ({destination}): {extract}" if extract else None
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        logger.debug("Wikipedia summary lookup failed for %s: %s", destination, exc)
        return None
    finally:
        if owns_client:
            http.close()


def search_destination_info(
    destination: str,
    interests: list[str] | None = None,
    max_results: int = 5,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> list[str]:
    """Search live web snippets for attractions, local food, and budget travel tips."""
    interest_str = ", ".join(interests or ["top attractions", "local food"])
    query = f"{destination} travel guide {interest_str} budget tips"
    notes: list[str] = []

    try:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results) or []
            for item in results:
                title = (item.get("title") or "").strip()
                body = (item.get("body") or "").strip()
                if title or body:
                    notes.append(f"{title}: {body}")
    except (DDGSException, ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("DuckDuckGo search unavailable for %s: %s", destination, exc)

    if not notes:
        wiki = _fetch_wikipedia_summary(destination, timeout=timeout, client=client)
        if wiki:
            notes.append(wiki)

    if not notes:
        notes.append(
            f"Live web search returned no results for {destination}; rely on standard local travel knowledge."
        )

    return notes
