"""Tavily web search, used only as a fallback when the docs do not cover a question.

Free tier is ~1,000 credits/month (1 credit per basic search), so a daily budget guards it.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from app.ratelimit import RateLimiter

SEARCH_URL = "https://api.tavily.com/search"
MAX_RESULT_CHARS = 1200


@dataclass
class WebResult:
    title: str
    url: str
    content: str

    @property
    def domain(self) -> str:
        return urlparse(self.url).netloc.removeprefix("www.")


class WebSearchError(RuntimeError):
    pass


class TavilyClient:
    def __init__(self, api_key: str, daily_budget: int = 30):
        if not api_key:
            raise WebSearchError("TAVILY_API_KEY is empty")
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=20.0,
        )
        self._budget = RateLimiter(per_ip_per_minute=10, global_per_day=daily_budget)

    def search(self, query: str, max_results: int = 4) -> list[WebResult]:
        """Return up to max_results results, or [] when over budget or on any provider error."""
        if self._budget.check("web"):
            return []
        try:
            resp = self._client.post(
                SEARCH_URL,
                json={"query": query, "max_results": max_results, "search_depth": "basic",
                      "include_answer": False},
            )
        except httpx.TransportError:
            return []
        if resp.status_code != 200:
            return []
        out: list[WebResult] = []
        for r in resp.json().get("results", []):
            url = str(r.get("url", ""))
            if not url.startswith(("http://", "https://")):
                continue
            out.append(WebResult(str(r.get("title", ""))[:200], url, str(r.get("content", ""))[:MAX_RESULT_CHARS]))
        return out
