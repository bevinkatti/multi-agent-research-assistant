# ============================================================
# agents/search_agent.py
#
# Search Agent — LangGraph node that:
# 1. Accepts a research query from graph state
# 2. Calls WebSearchTool (Tavily, max 3 results)
# 3. Truncates snippets to <= 300 chars and synthesizes via Groq
# 4. Returns structured AgentResult back to the orchestrator
# ============================================================

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import settings
from logger import AgentCallLogger, get_logger
from tools.web_search import SearchResponse, WebSearchTool

logger = get_logger(__name__)


# ── Shared State Schema ────────────────────────────────────────────────────────

class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class AgentResult:
    """Standardized result returned by every agent."""
    agent_name: str
    status: AgentStatus
    output: str
    raw_data: Any = None
    error: Optional[str] = None
    latency_ms: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "status": self.status.value,
            "output": self.output,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }


class ResearchState(TypedDict, total=False):
    """Shared LangGraph state flowing through the 4-agent pipeline."""
    query: str
    effective_query: Optional[str]
    retry_count: int
    retry_reason: Optional[str]
    search_result: Optional[AgentResult]
    reader_result: Optional[AgentResult]
    critic_result: Optional[AgentResult]
    final_answer: Optional[str]
    sources: list[str]
    errors: list[str]
    metadata: dict


# ── LLM Factory with Invoke + Stream Support ───────────────────────────────────

_GROQ_FALLBACK_MODELS = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
)
_UNAVAILABLE_GROQ_MODELS: set[str] = set()


class _LLMFallback:
    """
    Lazy multi-provider LLM wrapper supporting both ainvoke() and astream().
    Tries configured Groq model first, automatically falls back across active
    Groq models if a model ID returns 404/model_not_found, then optional Gemini.
    Never crashes app startup when keys are unset; validates keys at call time.
    """

    def __init__(self, temperature: float = 0.1, max_tokens: int = 1024):
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._instances: dict[str, Any] = {}

    def _get_providers(self) -> list[tuple[str, Any]]:
        providers: list[tuple[str, Any]] = []

        if settings.groq_api_key:
            candidate_models = [settings.groq_model_name, *_GROQ_FALLBACK_MODELS]
            seen: set[str] = set()
            for model_id in candidate_models:
                if not model_id or model_id in seen or model_id in _UNAVAILABLE_GROQ_MODELS:
                    continue
                seen.add(model_id)
                key = f"Groq:{model_id}"
                if key not in self._instances:
                    self._instances[key] = ChatGroq(
                        api_key=settings.groq_api_key,
                        model=model_id,
                        temperature=self._temperature,
                        max_tokens=self._max_tokens,
                    )
                providers.append((key, self._instances[key]))

        if settings.google_api_key:
            if "Gemini" not in self._instances:
                self._instances["Gemini"] = ChatGoogleGenerativeAI(
                    api_key=settings.google_api_key,
                    model=settings.google_model_name,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
            providers.append(("Gemini", self._instances["Gemini"]))

        if not providers:
            raise ValueError(
                "No LLM provider configured. Set GROQ_API_KEY (or GOOGLE_API_KEY) in environment."
            )
        return providers

    @staticmethod
    def _maybe_mark_unavailable(name: str, exc: Exception) -> None:
        if name.startswith("Groq:"):
            err_lower = str(exc).lower()
            if "model_not_found" in err_lower or "does not exist" in err_lower:
                _UNAVAILABLE_GROQ_MODELS.add(name.split(":", 1)[1])

    async def ainvoke(self, messages: list[Any]) -> Any:
        providers = self._get_providers()
        last_error: Optional[Exception] = None
        for name, llm in providers:
            try:
                return await llm.ainvoke(messages)
            except Exception as exc:
                self._maybe_mark_unavailable(name, exc)
                logger.warning(
                    "llm_provider_failed",
                    provider=name,
                    error=str(exc),
                )
                last_error = exc
        raise last_error or RuntimeError("LLM invocation failed")

    async def astream(self, messages: list[Any]) -> AsyncIterator[str]:
        providers = self._get_providers()
        last_error: Optional[Exception] = None
        for name, llm in providers:
            emitted_any = False
            try:
                async for chunk in llm.astream(messages):
                    content = getattr(chunk, "content", "")
                    if isinstance(content, list):
                        text = "".join(
                            part.get("text", "") if isinstance(part, dict) else str(part)
                            for part in content
                        )
                    else:
                        text = str(content or "")
                    if text:
                        emitted_any = True
                        yield text
                return
            except Exception as exc:
                self._maybe_mark_unavailable(name, exc)
                logger.warning(
                    "llm_stream_provider_failed",
                    provider=name,
                    emitted_any=emitted_any,
                    error=str(exc),
                )
                last_error = exc
                if emitted_any:
                    raise
        if last_error:
            raise last_error


def get_llm(temperature: float = 0.1, max_tokens: int = 1024) -> _LLMFallback:
    """Returns a lazy multi-provider LLM wrapper (Groq -> Gemini)."""
    return _LLMFallback(temperature=temperature, max_tokens=max_tokens)


# ── Search Agent ───────────────────────────────────────────────────────────────

class SearchAgent:
    """Researches a query via Tavily (max 3 results) + lean Groq synthesis."""

    SYSTEM_PROMPT = (
        "Synthesize ONLY the provided search snippets into a factual, cited summary "
        "(120-220 words). Use inline citations [1], [2]. Do not invent facts. "
        "End with 'Sources:' listing URLs used."
    )

    def __init__(self, search_tool: Optional[WebSearchTool] = None, llm: Optional[Any] = None):
        self._search_tool = search_tool or WebSearchTool()
        self._llm = llm or get_llm(temperature=0.1, max_tokens=1024)
        logger.info(
            "search_agent_initialized",
            provider=settings.default_llm_provider,
            model=settings.get_llm_model_name(),
        )

    async def run(self, state: ResearchState) -> ResearchState:
        query = state.get("effective_query") or state.get("query", "")
        if not query:
            logger.warning("search_agent_empty_query")
            return {
                **state,
                "search_result": AgentResult(
                    agent_name="SearchAgent",
                    status=AgentStatus.FAILED,
                    output="",
                    error="Empty query provided",
                ),
            }

        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self._execute(query),
                timeout=settings.agent_timeout_seconds,
            )
        except asyncio.TimeoutError:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error("search_agent_timeout", query=query, latency_ms=latency_ms)
            result = AgentResult(
                agent_name="SearchAgent",
                status=AgentStatus.TIMEOUT,
                output="",
                error=f"Search timed out after {settings.agent_timeout_seconds}s",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error("search_agent_error", query=query, error=str(exc))
            result = AgentResult(
                agent_name="SearchAgent",
                status=AgentStatus.FAILED,
                output="",
                error=str(exc),
                latency_ms=latency_ms,
            )

        current_sources = list(state.get("sources", []))
        current_errors = list(state.get("errors", []))

        if result.status == AgentStatus.SUCCESS and result.raw_data:
            new_sources = [r.url for r in result.raw_data.results if r.url]
            for src in new_sources:
                if src not in current_sources:
                    current_sources.append(src)

        if result.error:
            current_errors.append(f"SearchAgent: {result.error}")

        return {
            **state,
            "search_result": result,
            "sources": current_sources,
            "errors": current_errors,
        }

    async def _execute(self, query: str) -> AgentResult:
        start = time.perf_counter()
        with AgentCallLogger(logger, "SearchAgent", query) as call_log:
            # Tavily free tier: max 3 results
            search_response: SearchResponse = await self._search_tool.search(
                query=query,
                max_results=3,
                search_depth="basic",
                include_answer=True,
            )

            if not search_response.success:
                return AgentResult(
                    agent_name="SearchAgent",
                    status=AgentStatus.FAILED,
                    output="",
                    error=search_response.error,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                )

            synthesized = await self._synthesize(query, search_response)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            call_log.set_output(synthesized[:200])

            return AgentResult(
                agent_name="SearchAgent",
                status=AgentStatus.SUCCESS,
                output=synthesized,
                raw_data=search_response,
                latency_ms=latency_ms,
                metadata={
                    "result_count": len(search_response.results),
                    "had_quick_answer": search_response.answer is not None,
                },
            )

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=settings.retry_base_delay, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    async def _synthesize(self, query: str, search_response: SearchResponse) -> str:
        # Lean prompt: max 3 results, each snippet <= 300 chars
        context = search_response.to_context_string(max_snippet_chars=300)
        user_prompt = (
            f"Query: {query}\n\n"
            f"Search Snippets:\n{context}\n\n"
            "Synthesize a clear, cited summary."
        )
        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        response = await self._llm.ainvoke(messages)
        return response.content.strip()

    async def search(self, query: str) -> AgentResult:
        state: ResearchState = {"query": query, "sources": [], "errors": []}
        new_state = await self.run(state)
        return new_state["search_result"]
