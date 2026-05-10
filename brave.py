"""
Brave Search API mini-library.
Covers: web search and LLM context (for RAG / grounding).

Usage:
    from brave import BraveSearch

    brave = BraveSearch()                          # reads BRAVE_API_KEY from env
    brave = BraveSearch(api_key="BSA...")           # or pass explicitly

    results = brave.web_search("python asyncio")
    context = brave.llm_context("latest AI news")
"""

import os
import requests

BASE_URL = "https://api.search.brave.com/res/v1"


class BraveSearchError(Exception):
    """Raised when the Brave API returns a non-2xx response."""
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self.body = body
        super().__init__(f"Brave API error {status_code}: {body}")


class BraveSearch:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("BRAVE_API_KEY")
        if not self.api_key:
            raise ValueError("Brave API key required: pass api_key= or set BRAVE_API_KEY env var")
        self._session = requests.Session()
        self._session.headers.update({
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
        })

    def _get(self, path: str, params: dict) -> dict:
        url = BASE_URL + path
        # drop None values
        params = {k: v for k, v in params.items() if v is not None}
        resp = self._session.get(url, params=params)
        if not resp.ok:
            try:
                body = resp.json()
            except Exception:
                body = {"raw": resp.text}
            raise BraveSearchError(resp.status_code, body)
        return resp.json()

    def web_search(
        self,
        query: str,
        *,
        count: int | None = None,
        offset: int | None = None,
        country: str | None = None,
        search_lang: str | None = None,
        ui_lang: str | None = None,
        safesearch: str | None = None,       # "off" | "moderate" | "strict"
        freshness: str | None = None,         # "pd" | "pw" | "pm" | "py" | "YYYY-MM-DDtoYYYY-MM-DD"
        extra_snippets: bool | None = None,
    ) -> dict:
        """
        Search the web. Returns the raw API response dict.

        Key response fields:
          response["web"]["results"]  -> list of {title, url, description, age}
          response["query"]           -> query metadata
        """
        return self._get("/web/search", {
            "q": query,
            "count": count,
            "offset": offset,
            "country": country,
            "search_lang": search_lang,
            "ui_lang": ui_lang,
            "safesearch": safesearch,
            "freshness": freshness,
            "extra_snippets": extra_snippets,
        })

    def llm_context(
        self,
        query: str,
        *,
        count: int | None = None,
        country: str | None = None,
        search_lang: str | None = None,
        freshness: str | None = None,
        maximum_number_of_urls: int | None = None,
        maximum_number_of_tokens: int | None = None,        # 1024-32768, default 8192
        maximum_number_of_snippets: int | None = None,      # 1-100, default 50
        maximum_number_of_tokens_per_url: int | None = None,
        maximum_number_of_snippets_per_url: int | None = None,
        context_threshold_mode: str | None = None,          # "balanced" | "strict" | "lenient" | "disabled"
    ) -> dict:
        """
        Retrieve LLM-optimised grounding context for a query.

        Key response fields:
          response["grounding"]  -> LLMContext with text snippets ready for injection
          response["sources"]    -> dict keyed by URL with {title, hostname, age}
        """
        return self._get("/llm/context", {
            "q": query,
            "count": count,
            "country": country,
            "search_lang": search_lang,
            "freshness": freshness,
            "maximum_number_of_urls": maximum_number_of_urls,
            "maximum_number_of_tokens": maximum_number_of_tokens,
            "maximum_number_of_snippets": maximum_number_of_snippets,
            "maximum_number_of_tokens_per_url": maximum_number_of_tokens_per_url,
            "maximum_number_of_snippets_per_url": maximum_number_of_snippets_per_url,
            "context_threshold_mode": context_threshold_mode,
        })

    def web_results(self, query: str, **kwargs) -> list[dict]:
        """Convenience wrapper — returns just the list of web result dicts."""
        data = self.web_search(query, **kwargs)
        return data.get("web", {}).get("results", [])

    def grounding_text(self, query: str, **kwargs) -> str:
        """
        Convenience wrapper for LLM use — returns the grounding content as a
        single string ready to paste into a system / context message.
        """
        data = self.llm_context(query, **kwargs)
        grounding = data.get("grounding", {})

        parts: list[str] = []
        for item in grounding.get("generic", []):
            if isinstance(item, dict):
                # Each item has a "snippets" list of strings
                for snippet in item.get("snippets", []):
                    if isinstance(snippet, str) and snippet:
                        parts.append(snippet)
            elif isinstance(item, str) and item:
                parts.append(item)

        return "\n\n".join(parts)
