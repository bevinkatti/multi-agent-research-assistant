# ============================================================
# api/main.py
#
# Production FastAPI backend serving both /api/* and Next.js static export:
# - Lifespan warm-up of SentenceTransformer + ChromaVectorStore
# - Public routes: GET /api/health, GET /api/index/stats, GET /api/evaluate/latest
# - Public rate-limited SSE: POST /api/research (slowapi 5/min/IP, TTLCache)
# - Admin X-API-Key routes: POST /api/ingest (clears cache), POST /api/evaluate (SSE)
# - StaticFiles mounted at "/" LAST so /api/* is never shadowed
# ============================================================

import asyncio
import hmac
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Literal, Optional

from cachetools import TTLCache
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from agents.orchestrator import ResearchOrchestrator
from config import settings
from evaluation.ragas_eval import RAGASEvaluator, get_benchmark_questions
from logger import configure_logging, get_logger
from tools.chroma_store import ChromaVectorStore, load_embedding_model

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)

configure_logging(settings.log_level)
logger = get_logger(__name__)


# ── Rate Limiter (Proxy-Aware via X-Forwarded-For) ─────────────────────────────

def get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first_ip = xff.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return get_remote_address(request) or "127.0.0.1"


limiter = Limiter(key_func=get_client_ip, headers_enabled=False)


# ── Shared Runtime State & Safe SSE Cache ──────────────────────────────────────

_vector_store: Optional[ChromaVectorStore] = None
_orchestrator: Optional[ResearchOrchestrator] = None
_research_cache: TTLCache = TTLCache(
    maxsize=settings.cache_maxsize,
    ttl=settings.cache_ttl_seconds,
)
_startup_time = time.time()


# ── Lifespan Warm-Up ───────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Warm-load all-MiniLM-L6-v2 and probe ChromaDB storage at startup
    so the first user request incurs zero cold-start embedding latency.
    """
    global _vector_store, _orchestrator

    logger.info("api_startup_begin")
    start = time.perf_counter()

    encoder = await asyncio.to_thread(load_embedding_model, settings.embedding_model)
    _vector_store = ChromaVectorStore(encoder=encoder)
    _orchestrator = ResearchOrchestrator(vector_store=_vector_store)

    elapsed = round((time.perf_counter() - start) * 1000, 2)
    stats = _vector_store.get_stats()
    logger.info(
        "api_startup_complete",
        elapsed_ms=elapsed,
        storage_path=stats["storage_path"],
        is_ephemeral=stats["is_ephemeral"],
        chunk_count=stats["chunk_count"],
    )

    yield

    logger.info("api_shutdown_begin")
    if _vector_store:
        await _vector_store.save()
    logger.info("api_shutdown_complete")


# ── FastAPI App ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="Production multi-agent research system with ChromaDB, Critic verification, and RAGAS evaluation.",
    version="2.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Security Dependency (Admin X-API-Key) ──────────────────────────────────────

def require_admin_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    expected = settings.research_api_key
    if not expected or not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or unconfigured X-API-Key.",
        )
    if not hmac.compare_digest(x_api_key.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-API-Key.",
        )
    return x_api_key


# ── Pydantic Schemas ───────────────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 3:
            raise ValueError("Query must be at least 3 characters.")
        if len(cleaned) > 500:
            raise ValueError("Query must not exceed 500 characters.")
        return cleaned


class IngestRequest(BaseModel):
    sources: list[str] = Field(..., min_length=1)


class EvalRequest(BaseModel):
    mode: Literal["quick", "full"] = Field(default="quick")
    skip_ragas: bool = Field(default=False)


# ── Helpers ────────────────────────────────────────────────────────────────────

def get_orchestrator() -> ResearchOrchestrator:
    if _orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")
    return _orchestrator


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _replay_cached_sse(cached: dict[str, Any]) -> AsyncGenerator[str, None]:
    """Emit fast synthetic SSE sequence matching live contract with cached=true."""
    for status_evt in cached.get("agent_statuses", []):
        yield _format_sse("agent_status", status_evt)

    if cached.get("critic_score"):
        yield _format_sse("critic_score", cached["critic_score"])

    if cached.get("sources"):
        yield _format_sse("sources", cached["sources"])

    yield _format_sse(
        "agent_status",
        {"agent": "synthesizer", "status": "running", "latency_ms": None},
    )

    answer = cached.get("final_answer", "")
    chunk_size = 48
    for i in range(0, len(answer), chunk_size):
        yield _format_sse("token", {"content": answer[i : i + chunk_size]})
        await asyncio.sleep(0)

    yield _format_sse(
        "agent_status",
        {"agent": "synthesizer", "status": "done", "latency_ms": cached.get("synth_latency_ms", 1)},
    )
    yield _format_sse(
        "done",
        {"total_latency_ms": cached.get("total_latency_ms", 1), "cached": True},
    )


async def _live_research_sse(
    query: str,
    cache_key: str,
    orchestrator: ResearchOrchestrator,
) -> AsyncGenerator[str, None]:
    """
    Stream live events from ResearchOrchestrator and buffer plain dict
    for TTLCache only when stream completes without error.
    """
    agent_statuses: list[dict[str, Any]] = []
    critic_score: Optional[dict[str, Any]] = None
    sources: Optional[dict[str, Any]] = None
    token_parts: list[str] = []
    synth_latency_ms: int = 0
    total_latency_ms: int = 0
    had_error = False

    async for event_name, payload in orchestrator.stream_research(query):
        yield _format_sse(event_name, payload)

        if event_name == "agent_status":
            if payload.get("agent") == "synthesizer":
                if payload.get("status") == "done" and payload.get("latency_ms") is not None:
                    synth_latency_ms = int(payload["latency_ms"])
            elif payload.get("status") in ("done", "failed"):
                agent_statuses.append(payload)
        elif event_name == "critic_score":
            critic_score = payload
        elif event_name == "sources":
            sources = payload
        elif event_name == "token":
            token_parts.append(payload.get("content", ""))
        elif event_name == "done":
            total_latency_ms = int(payload.get("total_latency_ms", 0))
        elif event_name == "error":
            had_error = True

    final_answer = "".join(token_parts).strip()
    if not had_error and final_answer:
        _research_cache[cache_key] = {
            "agent_statuses": agent_statuses,
            "critic_score": critic_score,
            "sources": sources,
            "final_answer": final_answer,
            "synth_latency_ms": synth_latency_ms,
            "total_latency_ms": total_latency_ms,
        }


# ── Public API Endpoints ───────────────────────────────────────────────────────

@app.get("/api/health", tags=["System"])
async def health_check():
    orchestrator = get_orchestrator()
    stats = orchestrator.get_index_stats()
    return {
        "status": "healthy",
        "version": "2.0.0",
        "model": settings.get_llm_model_name(),
        "index_size": stats["chunk_count"],
        "document_count": stats["document_count"],
        "is_ephemeral": stats["is_ephemeral"],
        "storage_path": stats["storage_path"],
        "uptime_seconds": round(time.time() - _startup_time, 1),
    }


@app.get("/api/index/stats", tags=["Documents"])
async def index_stats():
    orchestrator = get_orchestrator()
    return orchestrator.get_index_stats()


@app.post("/api/research", tags=["Research"])
@limiter.limit(settings.rate_limit_research)
async def research(request: Request, body: ResearchRequest):
    """
    Public demo SSE endpoint rate-limited to 5/minute per client IP (X-Forwarded-For).
    Enforces max query length of 500 chars and serves safe TTLCache replays.
    """
    request_id = str(uuid.uuid4())[:8]
    clean_query = body.query.strip()
    cache_key = clean_query.lower()
    orchestrator = get_orchestrator()

    logger.info(
        "research_request",
        request_id=request_id,
        client_ip=get_client_ip(request),
        query_len=len(clean_query),
        cache_hit=cache_key in _research_cache,
    )

    cached_entry = _research_cache.get(cache_key)
    generator = (
        _replay_cached_sse(cached_entry)
        if cached_entry is not None
        else _live_research_sse(clean_query, cache_key, orchestrator)
    )

    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Request-ID": request_id,
        },
    )


@app.get("/api/evaluate/latest", tags=["Evaluation"])
async def get_latest_results():
    """Public endpoint serving pre-computed 30-question benchmark JSON."""
    report_path = Path(settings.eval_output_path)
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark report found. Run offline eval/run_benchmark.py first.",
        )
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Admin-Protected API Endpoints (X-API-Key) ──────────────────────────────────

@app.post("/api/ingest", tags=["Documents"])
async def ingest_documents(
    request: Request,
    _: str = Depends(require_admin_api_key),
):
    """
    Admin-protected document ingestion supporting both:
    - multipart/form-data (PDF file uploads + optional URL strings)
    - application/json ({"sources": ["https://..."]})
    Clears the research TTLCache immediately on success.
    """
    request_id = str(uuid.uuid4())[:8]
    orchestrator = get_orchestrator()
    content_type = (request.headers.get("content-type") or "").lower()

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            uploaded_files: list[tuple[str, bytes]] = []
            urls: list[str] = []

            for key, value in form.multi_items():
                if hasattr(value, "read") and hasattr(value, "filename"):
                    filename = value.filename or "upload.pdf"
                    if not filename.lower().endswith(".pdf"):
                        raise HTTPException(
                            status_code=400,
                            detail=f"Only PDF files are supported: {filename}",
                        )
                    file_bytes = await value.read()
                    if len(file_bytes) > 25 * 1024 * 1024:
                        raise HTTPException(
                            status_code=400,
                            detail=f"File {filename} exceeds 25 MB limit.",
                        )
                    uploaded_files.append((filename, file_bytes))
                elif key in ("url", "urls", "sources") and isinstance(value, str):
                    for line in value.splitlines():
                        cleaned = line.strip()
                        if cleaned:
                            urls.append(cleaned)

            if not uploaded_files and not urls:
                raise HTTPException(
                    status_code=400,
                    detail="Provide at least one PDF file or URL to ingest.",
                )

            result = await orchestrator.ingest_uploads_and_urls(uploaded_files, urls)
        else:
            try:
                raw_json = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid JSON request body.")
            parsed = IngestRequest(**raw_json)
            result = await orchestrator.ingest(parsed.sources)

        # PERF 3: Clear cached research answers immediately upon successful ingest
        _research_cache.clear()
        logger.info(
            "ingest_cache_cleared",
            request_id=request_id,
            chunks_added=result.get("total_chunks_added", 0),
        )

        return {"request_id": request_id, **result}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("ingest_failed", request_id=request_id, error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/evaluate", tags=["Evaluation"])
async def run_evaluation(
    body: EvalRequest,
    _: str = Depends(require_admin_api_key),
):
    """
    Admin-protected SSE streaming evaluation endpoint.
    mode="quick" (default) runs 5 representative questions across categories.
    mode="full" runs all 30 questions with rate-limit pacing and saves results.
    """
    orchestrator = get_orchestrator()
    questions = get_benchmark_questions(body.mode)
    queue: asyncio.Queue[Optional[tuple[str, dict[str, Any]]]] = asyncio.Queue()

    async def _progress(event: str, data: dict[str, Any]) -> None:
        await queue.put((event, data))

    async def _runner() -> None:
        try:
            evaluator = RAGASEvaluator(
                orchestrator=orchestrator,
                output_path=settings.eval_output_path,
            )
            pace = 2.5 if body.mode == "full" else 0.5
            await evaluator.run_benchmark(
                questions=questions,
                max_concurrent=1,
                skip_ragas=body.skip_ragas,
                pace_seconds=pace,
                save_report=(body.mode == "full"),
                on_progress=_progress,
            )
        except Exception as exc:
            logger.error("eval_sse_failed", error=str(exc))
            await queue.put(("error", {"message": str(exc)}))
        finally:
            await queue.put(None)

    async def _stream() -> AsyncGenerator[str, None]:
        task = asyncio.create_task(_runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev, payload = item
                yield _format_sse(ev, payload)
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── Global Error Handler ───────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(
        "unhandled_exception",
        path=request.url.path,
        error=str(exc),
        error_type=type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )


# ── Static Frontend Mount (Registered LAST so /api/* is never shadowed) ────────

_STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "out"
if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
