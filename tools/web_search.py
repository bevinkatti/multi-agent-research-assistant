# ============================================================
# tools/web_search.py
#
# Tavily-backed web search tool with:
# - Async execution (non-blocking for FastAPI)
# - Exponential backoff retry (max 3 attempts)
# - Lazy API key validation (never crashes startup if key missing)
# - Lean snippet formatting (<= 300 chars per result for Groq free tier)
# ============================================================

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional

from tavily import TavilyClient, MissingAPIKeyError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config import settings
from logger import get_logger, AgentCallLogger

logger = get_logger(__name__)


# ── Typed Result Schema ────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """A single search result from Tavily."""
    title: str
    url: str
    content: str
    score: float = 0.0
    raw_content: Optional[str] = None


@dataclass
class SearchResponse:
    """Normalized response returned to the agent layer."""
    query: str
    results: list[SearchResult] = field(default_factory=list)
    answer: Optional[str] = None
    success: bool = True
    error: Optional[str] = None

    def to_context_string(self, max_snippet_chars: int = 300) -> str:
        """
        Formats search results into a lean LLM-ready context string.
        Each snippet is truncated to max_snippet_chars (default 300).
        """
        if not self.success:
            return f"Search failed: {self.error}"

        parts = []
        if self.answer:
            parts.append(f"Quick Answer: {self.answer.strip()[:max_snippet_chars]}\n")

        for i, r in enumerate(self.results, 1):
            snippet = r.content.strip()[:max_snippet_chars]
            parts.append(
                f"[{i}] {r.title}\n"
                f"    URL: {r.url}\n"
                f"    {snippet}\n"
            )

        return "\n".join(parts) if parts else "No results found."


# ── Core Search Tool ───────────────────────────────────────────────────────────

class WebSearchTool:
    """Async wrapper around the Tavily search API."""

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key if api_key is not None else settings.tavily_api_key
        self._client: Optional[TavilyClient] = (
            TavilyClient(api_key=self._api_key) if self._api_key else None
        )
        logger.info(
            "web_search_tool_initialized",
            model="tavily",
            configured=self._client is not None,
        )

    def _get_client(self) -> TavilyClient:
        if self._client is None:
            key = self._api_key or settings.tavily_api_key
            if not key:
                raise MissingAPIKeyError(
                    "TAVILY_API_KEY is not set. Configure it in .env or Space Secrets."
                )
            self._client = TavilyClient(api_key=key)
        return self._client

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(
            multiplier=settings.retry_base_delay,
            min=1,
            max=10,
        ),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, Exception)),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    def _search_sync(
        self,
        query: str,
        max_results: int,
        search_depth: str,
        include_answer: bool,
    ) -> dict:
        client = self._get_client()
        return client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_answer=include_answer,
            include_raw_content=False,
        )

    async def search(
        self,
        query: str,
        max_results: int = 3,
        search_depth: str = "basic",
        include_answer: bool = True,
    ) -> SearchResponse:
        """Async search limited by default to max 3 Tavily results."""
        with AgentCallLogger(logger, "WebSearchTool", query):
            try:
                if not (self._api_key or settings.tavily_api_key):
                    return SearchResponse(
                        query=query,
                        success=False,
                        error="TAVILY_API_KEY is not configured.",
                    )

                raw = await asyncio.to_thread(
                    self._search_sync,
                    query,
                    max_results,
                    search_depth,
                    include_answer,
                )
                return self._parse_response(query, raw)

            except MissingAPIKeyError as e:
                logger.error("tavily_api_key_missing", error=str(e))
                return SearchResponse(
                    query=query,
                    success=False,
                    error="Tavily API key missing or invalid.",
                )
            except Exception as e:
                logger.error(
                    "web_search_failed",
                    query=query,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                return SearchResponse(
                    query=query,
                    success=False,
                    error=f"Search failed after {settings.max_retries} retries: {str(e)}",
                )

    def _parse_response(self, query: str, raw: dict) -> SearchResponse:
        results = []
        for item in raw.get("results", []):
            results.append(
                SearchResult(
                    title=item.get("title", "No title"),
                    url=item.get("url", ""),
                    content=item.get("content", ""),
                    score=float(item.get("score", 0.0)),
                    raw_content=item.get("raw_content"),
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return SearchResponse(
            query=query,
            results=results,
            answer=raw.get("answer"),
            success=True,
            error=None,
        )

    async def search_multiple(
        self,
        queries: list[str],
        max_results: int = 3,
    ) -> list[SearchResponse]:
        tasks = [self.search(query, max_results=max_results) for query in queries]
        return await asyncio.gather(*tasks)


def get_web_search_tool() -> WebSearchTool:
    return WebSearchTool()
