# ============================================================
# agents/orchestrator.py
#
# LangGraph StateGraph ResearchOrchestrator:
# 1. parallel_research: SearchAgent + ReaderAgent via asyncio.gather()
# 2. critic: LLM 5-dim scoring + heuristic cross-check via asyncio.gather()
# 3. Conditional retry routing (max 2 retries) looping back to step 1
# 4. Synthesizer: streams tokens via Groq async streaming API over SSE
# ============================================================

import asyncio
import contextvars
import json
import logging
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agents.critic_agent import CriticAgent, CriticScorecard
from agents.reader_agent import ReaderAgent
from agents.search_agent import (
    AgentResult,
    AgentStatus,
    ResearchState,
    SearchAgent,
    get_llm,
)
from config import settings
from logger import AgentCallLogger, get_logger
from tools.chroma_store import ChromaVectorStore

logger = get_logger(__name__)

# Per-request async SSE emitter stored in ContextVar so LangGraph state stays clean
_SSECallback = Callable[[str, dict[str, Any]], Awaitable[None]]
_sse_emitter_var: contextvars.ContextVar[Optional[_SSECallback]] = (
    contextvars.ContextVar("sse_emitter", default=None)
)


async def _emit(event: str, data: dict[str, Any]) -> None:
    emitter = _sse_emitter_var.get()
    if emitter is not None:
        await emitter(event, data)


# ── Final Synthesizer ──────────────────────────────────────────────────────────

class _FinalSynthesizer:
    SYSTEM_PROMPT = (
        "You are a concise, authoritative research analyst.\n"
        "Use ONLY the provided Web Search findings, Document Analysis findings, and Critic scorecard.\n"
        "Prioritize Document Analysis for specific document claims and Web Search for broader/current context.\n"
        "Cite sources cleanly as [1], [2] (never emit 【...】 bracket tokens).\n"
        "Do not invent facts or add filler. Use markdown cleanly.\n"
        "Match length to query intent: brief for short/simple questions, structured depth for detailed queries."
    )

    def __init__(self, llm: Any):
        self._llm = llm

    def _build_messages(self, state: ResearchState) -> list[Any]:
        query = state.get("query", "")
        search_result: Optional[AgentResult] = state.get("search_result")
        reader_result: Optional[AgentResult] = state.get("reader_result")
        critic_result: Optional[AgentResult] = state.get("critic_result")

        search_text = (
            search_result.output
            if search_result and search_result.status == AgentStatus.SUCCESS
            else "Web search unavailable."
        )
        reader_text = (
            reader_result.output
            if reader_result and reader_result.status == AgentStatus.SUCCESS
            else "No relevant local documents."
        )

        # PERF 2: Pass critic scorecard as minified JSON (no verbose prose)
        critic_json = "{}"
        if critic_result and critic_result.status == AgentStatus.SUCCESS:
            scorecard: Optional[CriticScorecard] = critic_result.raw_data
            if scorecard:
                critic_json = json.dumps(
                    scorecard.to_compact_dict(), separators=(",", ":")
                )

        user_prompt = (
            f"Query: {query}\n\n"
            f"Web Findings:\n{search_text}\n\n"
            f"Document Findings:\n{reader_text}\n\n"
            f"Critic Scorecard JSON: {critic_json}\n\n"
            "Synthesize the final answer."
        )
        return [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

    async def stream_synthesize(
        self,
        state: ResearchState,
        on_token: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> str:
        """Stream final answer token-by-token via Groq async streaming API."""
        messages = self._build_messages(state)
        chunks: list[str] = []

        async for token in self._llm.astream(messages):
            if token:
                chunks.append(token)
                if on_token is not None:
                    await on_token(token)

        return "".join(chunks).strip()


# ── Parallel Execution Node ────────────────────────────────────────────────────

class _ParallelResearchNode:
    """Runs SearchAgent and ReaderAgent concurrently via asyncio.gather()."""

    def __init__(self, search_agent: SearchAgent, reader_agent: ReaderAgent):
        self._search = search_agent
        self._reader = reader_agent

    async def _run_search(self, state: ResearchState) -> ResearchState:
        await _emit(
            "agent_status",
            {"agent": "search", "status": "running", "latency_ms": None},
        )
        res_state = await self._search.run(state)
        sr: Optional[AgentResult] = res_state.get("search_result")
        status_str = (
            "done"
            if sr and sr.status == AgentStatus.SUCCESS
            else "failed"
        )
        await _emit(
            "agent_status",
            {
                "agent": "search",
                "status": status_str,
                "latency_ms": int(round(sr.latency_ms)) if sr else None,
            },
        )
        return res_state

    async def _run_reader(self, state: ResearchState) -> ResearchState:
        await _emit(
            "agent_status",
            {"agent": "reader", "status": "running", "latency_ms": None},
        )
        res_state = await self._reader.run(state)
        rr: Optional[AgentResult] = res_state.get("reader_result")
        status_str = (
            "done"
            if rr and rr.status == AgentStatus.SUCCESS
            else "failed"
        )
        await _emit(
            "agent_status",
            {
                "agent": "reader",
                "status": status_str,
                "latency_ms": int(round(rr.latency_ms)) if rr else None,
            },
        )
        return res_state

    async def run(self, state: ResearchState) -> ResearchState:
        query = state.get("effective_query") or state.get("query", "")
        logger.info("parallel_research_started", query=query)
        start = time.perf_counter()

        search_state, reader_state = await asyncio.gather(
            self._run_search(state),
            self._run_reader(state),
        )

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        logger.info("parallel_research_complete", elapsed_ms=elapsed)

        merged_sources: list[str] = []
        for s in search_state.get("sources", []) + reader_state.get("sources", []):
            if s and s not in merged_sources:
                merged_sources.append(s)

        merged_errors = list(state.get("errors", []))
        for err in search_state.get("errors", []) + reader_state.get("errors", []):
            if err not in merged_errors:
                merged_errors.append(err)

        return {
            **state,
            "search_result": search_state.get("search_result"),
            "reader_result": reader_state.get("reader_result"),
            "sources": merged_sources,
            "errors": merged_errors,
        }


# ── Orchestrator ───────────────────────────────────────────────────────────────

class ResearchOrchestrator:
    """
    LangGraph StateGraph orchestrator:
      parallel_research (Search || Reader) -> critic -> (retry <= 2 | synthesize)
    """

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        search_agent: Optional[SearchAgent] = None,
        reader_agent: Optional[ReaderAgent] = None,
        critic_agent: Optional[CriticAgent] = None,
        llm: Optional[Any] = None,
    ):
        self._vector_store = vector_store or ChromaVectorStore()
        self._llm = llm or get_llm(temperature=0.1, max_tokens=1024)

        self._search_agent = search_agent or SearchAgent()
        self._reader_agent = reader_agent or ReaderAgent(vector_store=self._vector_store)
        self._critic_agent = critic_agent or CriticAgent()
        self._parallel_node = _ParallelResearchNode(
            self._search_agent, self._reader_agent
        )
        self._synthesizer = _FinalSynthesizer(llm=self._llm)
        self._graph = self._build_graph()

        stats = self._vector_store.get_stats()
        logger.info(
            "orchestrator_initialized",
            provider=settings.default_llm_provider,
            model=settings.get_llm_model_name(),
            chunk_count=stats["chunk_count"],
            is_ephemeral=stats["is_ephemeral"],
        )

    def _build_graph(self) -> Any:
        graph = StateGraph(ResearchState)

        graph.add_node("parallel_research", self._parallel_node.run)
        graph.add_node("critic", self._critic_node)
        graph.add_node("refine_retry", self._refine_retry_node)
        graph.add_node("synthesize", self._synthesize_node)

        graph.set_entry_point("parallel_research")
        graph.add_edge("parallel_research", "critic")
        graph.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "synthesize": "synthesize",
                "retry": "refine_retry",
            },
        )
        graph.add_edge("refine_retry", "parallel_research")
        graph.add_edge("synthesize", END)

        return graph.compile()

    async def _critic_node(self, state: ResearchState) -> ResearchState:
        await _emit(
            "agent_status",
            {"agent": "critic", "status": "running", "latency_ms": None},
        )
        new_state = await self._critic_agent.run(state)
        cr: Optional[AgentResult] = new_state.get("critic_result")
        status_str = (
            "done" if cr and cr.status == AgentStatus.SUCCESS else "failed"
        )
        await _emit(
            "agent_status",
            {
                "agent": "critic",
                "status": status_str,
                "latency_ms": int(round(cr.latency_ms)) if cr else None,
            },
        )
        if cr and cr.raw_data:
            scorecard: CriticScorecard = cr.raw_data
            await _emit("critic_score", scorecard.to_sse_payload())
        return new_state

    def _route_after_critic(self, state: ResearchState) -> str:
        retry_count = state.get("retry_count", 0)
        if retry_count >= settings.max_orchestrator_retries:
            return "synthesize"

        # Don't loop if both research agents failed due to missing API keys
        sr: Optional[AgentResult] = state.get("search_result")
        rr: Optional[AgentResult] = state.get("reader_result")
        search_ok = sr is not None and sr.status == AgentStatus.SUCCESS
        reader_has_docs = (
            rr is not None
            and rr.status == AgentStatus.SUCCESS
            and (rr.metadata or {}).get("chunks_retrieved", 0) > 0
        )
        if not search_ok and not reader_has_docs:
            err_text = (sr.error or "") if sr else ""
            if "not configured" in err_text or "API key" in err_text:
                return "synthesize"

        critic_result: Optional[AgentResult] = state.get("critic_result")
        if critic_result is None or critic_result.status != AgentStatus.SUCCESS:
            return "synthesize"

        scorecard: Optional[CriticScorecard] = critic_result.raw_data
        if scorecard is None:
            return "synthesize"

        if not scorecard.passed:
            logger.info(
                "orchestrator_routing_retry",
                attempt=retry_count + 1,
                final_score=scorecard.final_score,
                recommendation=scorecard.recommendation,
            )
            return "retry"

        return "synthesize"

    async def _refine_retry_node(self, state: ResearchState) -> ResearchState:
        original_query = state.get("query", "")
        next_attempt = state.get("retry_count", 0) + 1
        suffix = (
            "key facts evidence"
            if next_attempt == 1
            else "overview mechanism examples"
        )
        refined_query = f"{original_query} {suffix}"

        cr: Optional[AgentResult] = state.get("critic_result")
        scorecard: Optional[CriticScorecard] = cr.raw_data if cr else None
        reason = (
            f"Final score {scorecard.final_score:.2f} below {CriticScorecard.PASS_THRESHOLD:.2f} threshold"
            if scorecard
            else "Insufficient quality score"
        )

        logger.info(
            "orchestrator_retrying_pipeline",
            attempt=next_attempt,
            refined_query=refined_query,
            reason=reason,
        )
        await _emit("retry", {"attempt": next_attempt, "reason": reason})

        return {
            **state,
            "effective_query": refined_query,
            "retry_count": next_attempt,
            "retry_reason": reason,
        }

    async def _synthesize_node(self, state: ResearchState) -> ResearchState:
        sources_payload = self._build_sources_payload(state)
        await _emit("sources", sources_payload)
        await _emit(
            "agent_status",
            {"agent": "synthesizer", "status": "running", "latency_ms": None},
        )

        start = time.perf_counter()
        final_answer = ""
        synth_status = "done"

        async def _on_token(tok: str) -> None:
            await _emit("token", {"content": tok})

        with AgentCallLogger(
            logger, "SynthesisNode", state.get("query", "")
        ) as call_log:
            try:
                final_answer = await asyncio.wait_for(
                    self._synthesizer.stream_synthesize(state, on_token=_on_token),
                    timeout=settings.agent_timeout_seconds,
                )
                call_log.set_output(final_answer[:200])
            except asyncio.TimeoutError:
                synth_status = "failed"
                final_answer = "Final synthesis timed out."
                logger.error("synthesis_timeout")
                await _emit("error", {"message": final_answer})
            except Exception as exc:
                synth_status = "failed"
                final_answer = f"Synthesis failed: {str(exc)}"
                logger.error("synthesis_failed", error=str(exc))
                await _emit("error", {"message": final_answer})

        latency_ms = int(round((time.perf_counter() - start) * 1000))
        await _emit(
            "agent_status",
            {"agent": "synthesizer", "status": synth_status, "latency_ms": latency_ms},
        )
        return {**state, "final_answer": final_answer}

    @staticmethod
    def _build_sources_payload(state: ResearchState) -> dict[str, list[dict]]:
        web_sources: list[dict] = []
        doc_sources: list[dict] = []

        sr: Optional[AgentResult] = state.get("search_result")
        if sr and sr.raw_data and getattr(sr.raw_data, "results", None):
            for r in sr.raw_data.results[:3]:
                web_sources.append({
                    "title": getattr(r, "title", ""),
                    "url": getattr(r, "url", ""),
                    "snippet": getattr(r, "content", "")[:240],
                    "score": round(float(getattr(r, "score", 0.0)), 3),
                })

        rr: Optional[AgentResult] = state.get("reader_result")
        if rr and rr.raw_data and getattr(rr.raw_data, "results", None):
            for r in rr.raw_data.results[:3]:
                doc_sources.append({
                    "source": getattr(r, "source", ""),
                    "chunk_id": getattr(r, "chunk_id", ""),
                    "preview": getattr(r, "text", "")[:240],
                    "score": round(float(getattr(r, "score", 0.0)), 3),
                })

        return {"web": web_sources, "documents": doc_sources}

    @staticmethod
    def _extract_raw_contexts(state: ResearchState) -> list[str]:
        contexts: list[str] = []
        sr: Optional[AgentResult] = state.get("search_result")
        if sr and sr.raw_data and getattr(sr.raw_data, "results", None):
            for r in sr.raw_data.results[:3]:
                content = getattr(r, "content", "")
                if content:
                    contexts.append(content.strip())

        rr: Optional[AgentResult] = state.get("reader_result")
        if rr and rr.raw_data and getattr(rr.raw_data, "results", None):
            for r in rr.raw_data.results[:3]:
                text = getattr(r, "text", "")
                if text:
                    contexts.append(text.strip())
        return contexts

    # ── Public API ─────────────────────────────────────────────────────────────

    async def run(self, query: str) -> dict:
        """Non-streaming full pipeline execution (used by RAGAS eval & JSON callers)."""
        pipeline_start = time.perf_counter()
        logger.info("orchestrator_run_started", query=query)

        initial_state: ResearchState = {
            "query": query,
            "effective_query": query,
            "retry_count": 0,
            "sources": [],
            "errors": [],
            "metadata": {},
        }

        final_state: ResearchState = await self._graph.ainvoke(initial_state)
        total_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)

        critic_scorecard = None
        critic_result: Optional[AgentResult] = final_state.get("critic_result")
        if critic_result and critic_result.raw_data:
            critic_scorecard = critic_result.raw_data.to_dict()

        return {
            "query": query,
            "final_answer": final_state.get("final_answer", ""),
            "sources": final_state.get("sources", []),
            "sources_detail": self._build_sources_payload(final_state),
            "retrieved_contexts": self._extract_raw_contexts(final_state),
            "errors": final_state.get("errors", []),
            "retry_count": final_state.get("retry_count", 0),
            "total_latency_ms": total_ms,
            "critic_scorecard": critic_scorecard,
            "agents": {
                "search": self._extract_agent_summary(final_state.get("search_result")),
                "reader": self._extract_agent_summary(final_state.get("reader_result")),
                "critic": self._extract_agent_summary(final_state.get("critic_result")),
            },
        }

    async def stream_research(self, query: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """
        Execute the LangGraph pipeline while yielding real-time SSE events:
        agent_status, critic_score, retry, sources, token, done, error.
        """
        queue: asyncio.Queue[Optional[tuple[str, dict[str, Any]]]] = asyncio.Queue()

        async def _enqueue(event: str, data: dict[str, Any]) -> None:
            await queue.put((event, data))

        async def _runner() -> None:
            token_reset = _sse_emitter_var.set(_enqueue)
            pipeline_start = time.perf_counter()
            had_error = False
            try:
                initial_state: ResearchState = {
                    "query": query,
                    "effective_query": query,
                    "retry_count": 0,
                    "sources": [],
                    "errors": [],
                    "metadata": {},
                }
                await self._graph.ainvoke(initial_state)
            except Exception as exc:
                had_error = True
                logger.error("orchestrator_stream_failed", query=query, error=str(exc))
                await queue.put(("error", {"message": str(exc)}))
            finally:
                _sse_emitter_var.reset(token_reset)
                if not had_error:
                    total_ms = int(round((time.perf_counter() - pipeline_start) * 1000))
                    await queue.put(
                        ("done", {"total_latency_ms": total_ms, "cached": False})
                    )
                await queue.put(None)

        task = asyncio.create_task(_runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def ingest(self, sources: list[str]) -> dict:
        return await self._reader_agent.ingest(sources)

    async def ingest_uploads_and_urls(
        self,
        files: list[tuple[str, bytes]],
        urls: list[str],
    ) -> dict:
        return await self._reader_agent.ingest_uploads_and_urls(files, urls)

    def get_index_stats(self) -> dict:
        return self._vector_store.get_stats()

    @staticmethod
    def _extract_agent_summary(result: Optional[AgentResult]) -> dict:
        if result is None:
            return {"status": "not_run", "latency_ms": 0, "error": None, "metadata": {}}
        return {
            "status": result.status.value,
            "latency_ms": result.latency_ms,
            "error": result.error,
            "metadata": result.metadata,
        }
