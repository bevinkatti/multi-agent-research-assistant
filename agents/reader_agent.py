# ============================================================
# agents/reader_agent.py
#
# Reader Agent — RAG node backed by ChromaDB PersistentClient:
# 1. Ingests PDFs (file path or uploaded bytes) and URLs
# 2. Retrieves top-3 semantically relevant chunks from ChromaDB
# 3. Truncates chunks to <= 400 chars for lean Groq synthesis
# 4. Returns structured AgentResult to the orchestrator
# ============================================================

import asyncio
import logging
import time
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agents.search_agent import (
    AgentResult,
    AgentStatus,
    ResearchState,
    get_llm,
)
from config import settings
from logger import AgentCallLogger, get_logger
from tools.chroma_store import (
    ChromaVectorStore,
    SearchResponse as VectorSearchResponse,
)
from tools.pdf_loader import LoadResult, PDFLoaderTool

logger = get_logger(__name__)


class ReaderAgent:
    """RAG Agent: ingest documents -> retrieve top-3 chunks -> synthesize answer."""

    SYSTEM_PROMPT = (
        "Answer ONLY from the provided document excerpts. Never use outside knowledge. "
        "If excerpts lack the answer, state that clearly. Cite inline as [Doc 1], [Doc 2]. "
        "Be concise (120-200 words) and end with 'Referenced chunks:'."
    )

    NO_DOCS_RESPONSE = (
        "No documents are currently indexed in the local knowledge base."
    )

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        llm: Optional[Any] = None,
    ):
        self._loader = PDFLoaderTool()
        self._store = vector_store or ChromaVectorStore()
        self._llm = llm or get_llm(temperature=0.0, max_tokens=1024)

        stats = self._store.get_stats()
        logger.info(
            "reader_agent_initialized",
            provider=settings.default_llm_provider,
            model=settings.get_llm_model_name(),
            chunk_count=stats["chunk_count"],
            is_ephemeral=stats["is_ephemeral"],
        )

    # ── Document Ingestion ─────────────────────────────────────────────────────

    async def ingest(self, sources: list[str]) -> dict:
        """Ingest local PDF paths or HTTP/HTTPS URLs into ChromaDB."""
        logger.info("reader_agent_ingesting", source_count=len(sources))
        load_results = await self._loader.load_multiple(sources)
        return await self._commit_load_results(load_results)

    async def ingest_uploads_and_urls(
        self,
        files: list[tuple[str, bytes]],
        urls: list[str],
    ) -> dict:
        """Ingest uploaded PDF byte payloads and/or URLs into ChromaDB."""
        tasks = [
            self._loader.load_pdf_bytes(pdf_bytes, filename)
            for filename, pdf_bytes in files
        ]
        if urls:
            tasks.extend(self._loader.load(u) for u in urls)

        if not tasks:
            stats = self._store.get_stats()
            return {
                "total_sources": 0,
                "successful_sources": 0,
                "total_chunks_added": 0,
                "index_size": stats["chunk_count"],
                "stats": stats,
                "details": [],
            }

        load_results = await asyncio.gather(*tasks)
        return await self._commit_load_results(load_results)

    async def _commit_load_results(self, load_results: list[LoadResult]) -> dict:
        total_added = 0
        summary = []

        for result in load_results:
            if not result.success:
                logger.warning(
                    "ingest_source_failed",
                    source=result.source,
                    error=result.error,
                )
                summary.append({
                    "source": result.source,
                    "success": False,
                    "error": result.error,
                    "chunks_added": 0,
                })
                continue

            added = await self._store.add_chunks(result.chunks)
            total_added += added
            summary.append({
                "source": result.source,
                "success": True,
                "chunks_loaded": result.chunk_count,
                "chunks_added": added,
            })

        await self._store.save()
        stats = self._store.get_stats()

        ingest_result = {
            "total_sources": len(load_results),
            "successful_sources": sum(1 for s in summary if s["success"]),
            "total_chunks_added": total_added,
            "index_size": stats["chunk_count"],
            "stats": stats,
            "details": summary,
        }
        logger.info(
            "ingest_complete",
            total_added=total_added,
            chunk_count=stats["chunk_count"],
            document_count=stats["document_count"],
        )
        return ingest_result

    # ── LangGraph Node Entry Point ─────────────────────────────────────────────

    async def run(self, state: ResearchState) -> ResearchState:
        query = state.get("effective_query") or state.get("query", "")
        if not query:
            return {
                **state,
                "reader_result": AgentResult(
                    agent_name="ReaderAgent",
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
            logger.error("reader_agent_timeout", query=query, latency_ms=latency_ms)
            result = AgentResult(
                agent_name="ReaderAgent",
                status=AgentStatus.TIMEOUT,
                output="",
                error=f"Reader timed out after {settings.agent_timeout_seconds}s",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error("reader_agent_error", query=query, error=str(exc))
            result = AgentResult(
                agent_name="ReaderAgent",
                status=AgentStatus.FAILED,
                output="",
                error=str(exc),
                latency_ms=latency_ms,
            )

        current_sources = list(state.get("sources", []))
        current_errors = list(state.get("errors", []))

        if result.status == AgentStatus.SUCCESS and result.raw_data:
            for r in result.raw_data.results:
                if r.source and r.source not in current_sources:
                    current_sources.append(r.source)

        if result.error:
            current_errors.append(f"ReaderAgent: {result.error}")

        return {
            **state,
            "reader_result": result,
            "sources": current_sources,
            "errors": current_errors,
        }

    async def _execute(self, query: str) -> AgentResult:
        start = time.perf_counter()
        with AgentCallLogger(logger, "ReaderAgent", query) as call_log:
            stats = self._store.get_stats()
            if stats["chunk_count"] == 0:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                call_log.set_output("0 chunks indexed")
                return AgentResult(
                    agent_name="ReaderAgent",
                    status=AgentStatus.SUCCESS,
                    output=self.NO_DOCS_RESPONSE,
                    raw_data=VectorSearchResponse(query=query, results=[], success=True),
                    latency_ms=latency_ms,
                    metadata={"chunks_retrieved": 0, "index_empty": True},
                )

            # Top-k = 3 ChromaDB chunks for lean prompt budget
            retrieval: VectorSearchResponse = await self._store.search(
                query=query,
                k=3,
                min_score=0.25,
            )

            if not retrieval.success:
                return AgentResult(
                    agent_name="ReaderAgent",
                    status=AgentStatus.FAILED,
                    output="",
                    error=f"Retrieval failed: {retrieval.error}",
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                )

            if not retrieval.results:
                return AgentResult(
                    agent_name="ReaderAgent",
                    status=AgentStatus.SUCCESS,
                    output=(
                        "No relevant excerpts found in the indexed documents "
                        f"for query: '{query}'."
                    ),
                    raw_data=retrieval,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                    metadata={"chunks_retrieved": 0, "index_empty": False},
                )

            synthesized = await self._synthesize(query, retrieval)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            call_log.set_output(synthesized[:200])

            return AgentResult(
                agent_name="ReaderAgent",
                status=AgentStatus.SUCCESS,
                output=synthesized,
                raw_data=retrieval,
                latency_ms=latency_ms,
                metadata={
                    "chunks_retrieved": len(retrieval.results),
                    "top_score": retrieval.results[0].score if retrieval.results else 0,
                    "sources_used": list({r.source for r in retrieval.results}),
                    "chunk_count": stats["chunk_count"],
                },
            )

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=settings.retry_base_delay, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    async def _synthesize(
        self,
        query: str,
        retrieval: VectorSearchResponse,
    ) -> str:
        # Lean prompt: max 3 chunks, each truncated to 400 chars
        context_parts = []
        for i, result in enumerate(retrieval.results[:3], 1):
            chunk_text = result.text.strip()[:400]
            context_parts.append(
                f"[Doc {i}] Source: {result.source} | ID: {result.chunk_id} | Sim: {result.score:.2f}\n"
                f"{chunk_text}"
            )
        context = "\n\n".join(context_parts)

        user_prompt = (
            f"Question: {query}\n\n"
            f"Document Excerpts:\n{context}\n\n"
            "Answer strictly using the excerpts above."
        )
        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        response = await self._llm.ainvoke(messages)
        return response.content.strip()

    async def ask(self, query: str) -> AgentResult:
        state: ResearchState = {"query": query, "sources": [], "errors": []}
        new_state = await self.run(state)
        return new_state["reader_result"]

    def get_index_stats(self) -> dict:
        return self._store.get_stats()
