import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from agents.critic_agent import (
    CriticAgent,
    compute_heuristic_verification,
)
from agents.orchestrator import ResearchOrchestrator
from agents.reader_agent import ReaderAgent
from agents.search_agent import AgentResult, AgentStatus, SearchAgent
from config import settings
from evaluation.ragas_eval import BENCHMARK_QUESTIONS, RAGASEvaluator, get_benchmark_questions
from tools.chroma_store import ChromaVectorStore, resolve_chroma_storage_path
from tools.pdf_loader import Chunk
from tools.web_search import SearchResponse, SearchResult


# ── Helpers ────────────────────────────────────────────────────────────────────

def _parse_sse_frames(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for raw_frame in body.strip().split("\n\n"):
        if not raw_frame.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in raw_frame.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class FakeLLM:
    """Mock LLM supporting ainvoke() and astream()."""

    def __init__(self, invoke_responses=None, stream_tokens=None):
        self.invoke_responses = list(invoke_responses or [])
        self.stream_tokens = list(stream_tokens or ["Verified ", "research ", "answer."])
        self.recorded_prompts: list[str] = []

    async def ainvoke(self, messages):
        self.recorded_prompts.append("\n".join(str(m.content) for m in messages))
        if self.invoke_responses:
            content = self.invoke_responses.pop(0)
        else:
            content = json.dumps({
                "faithfulness": {"score": 0.9, "explanation": "Cited."},
                "relevance": {"score": 0.9, "explanation": "On-topic."},
                "groundedness": {"score": 0.85, "explanation": "Specific."},
                "consistency": {"score": 0.9, "explanation": "Consistent."},
                "hallucination_safety": {"score": 0.9, "explanation": "Safe."},
                "summary": "Solid grounded output.",
            })
        return SimpleNamespace(content=content)

    async def astream(self, messages):
        self.recorded_prompts.append("\n".join(str(m.content) for m in messages))
        for tok in self.stream_tokens:
            yield tok


# ── 1. Heuristic Critic & Blended Scoring Tests ────────────────────────────────

def test_heuristic_verification_grounded_vs_hallucinated():
    raw_snippets = [
        "Transformers were introduced in 2017 and achieved 98.4% faithfulness across 1,200 test samples using multi-head attention."
    ]
    grounded_claim = (
        "Introduced in 2017, Transformers achieved 98.4% faithfulness across 1,200 test samples "
        "via multi-head attention."
    )
    res_good = compute_heuristic_verification(grounded_claim, raw_snippets)
    assert res_good.faithfulness_score >= 0.75
    assert res_good.hallucination_safety_score == 1.0
    assert res_good.verified_score >= 0.85

    hallucinated_claim = (
        "Introduced in 1999, Quantum Transformers achieved 42.7% accuracy across 9,999 samples."
    )
    res_bad = compute_heuristic_verification(hallucinated_claim, raw_snippets)
    assert res_bad.hallucination_safety_score == 0.0
    assert "1999" in res_bad.unverified_numbers
    assert "42.7%" in res_bad.unverified_numbers
    assert res_bad.verified_score < res_good.verified_score


def test_heuristic_verification_empty_sources():
    res = compute_heuristic_verification("Transformers reached 95% accuracy in 2024.", [])
    assert res.faithfulness_score == 0.0
    assert res.hallucination_safety_score == 0.0
    assert res.verified_score == 0.0


@pytest.mark.asyncio
async def test_critic_agent_parallel_blend_and_truncation():
    long_output = "Attention mechanism " + ("x" * 900)
    llm_json = json.dumps({
        "faithfulness": {"score": 0.8, "explanation": "Supported."},
        "relevance": {"score": 0.8, "explanation": "Relevant."},
        "groundedness": {"score": 0.8, "explanation": "Concrete."},
        "consistency": {"score": 0.8, "explanation": "Consistent."},
        "hallucination_safety": {"score": 0.8, "explanation": "Safe."},
        "summary": "Good.",
    })
    fake_llm = FakeLLM(invoke_responses=[llm_json])
    critic = CriticAgent(llm=fake_llm)

    search_raw = SearchResponse(
        query="attention",
        results=[
            SearchResult(
                title="Attention paper",
                url="https://example.com",
                content="Attention mechanism scales across sequences in 2017.",
                score=0.9,
            )
        ],
        success=True,
    )
    search_result = AgentResult(
        agent_name="SearchAgent",
        status=AgentStatus.SUCCESS,
        output=long_output,
        raw_data=search_raw,
        latency_ms=10.0,
    )
    reader_result = AgentResult(
        agent_name="ReaderAgent",
        status=AgentStatus.SUCCESS,
        output="No documents are currently indexed in the local knowledge base.",
        metadata={"chunks_retrieved": 0, "index_empty": True},
        latency_ms=1.0,
    )

    state = await critic.run({
        "query": "attention",
        "search_result": search_result,
        "reader_result": reader_result,
        "errors": [],
    })
    scorecard = state["critic_result"].raw_data
    assert scorecard.llm_score == pytest.approx(0.8, abs=1e-3)
    expected_final = round(0.6 * scorecard.llm_score + 0.4 * scorecard.verified_score, 3)
    assert scorecard.final_score == expected_final
    # Verify 500-char cap on each agent summary sent to LLM judge
    assert "x" * 520 not in fake_llm.recorded_prompts[0]


@pytest.mark.asyncio
async def test_critic_agent_handles_nested_json_response():
    nested_json = json.dumps({
        "search_agent": {
            "faithfulness": {"score": 0.92, "explanation": "Well cited."},
            "relevance": {"score": 0.95, "explanation": "Directly answers."},
            "groundedness": {"score": 0.9, "explanation": "Concrete."},
            "consistency": {"score": 0.9, "explanation": "Consistent."},
            "hallucination_safety": {"score": 0.95, "explanation": "Safe."},
        },
        "summary": "Strong answer.",
    })
    critic = CriticAgent(llm=FakeLLM(invoke_responses=[nested_json]))
    sc = await critic.critique(
        "What is Flash Attention?",
        "Flash Attention tiles QKV in SRAM.",
        "",
        raw_snippets=["Flash Attention tiles QKV in SRAM."],
    )
    assert sc.faithfulness.score == pytest.approx(0.92, abs=1e-3)
    assert sc.faithfulness.explanation == "Well cited."
    assert sc.llm_score > 0.9


# ── 2. ChromaDB Storage Probe, Fallback & Persistence Tests ────────────────────

def test_chroma_storage_fallback_when_primary_unwritable(tmp_path):
    primary_dir = tmp_path / "blocked_primary"
    fallback_dir = tmp_path / "writable_fallback"

    with patch("tools.chroma_store._probe_writable") as mock_probe:
        def side_effect(path: Path):
            if path == primary_dir:
                raise PermissionError("Read-only filesystem")
            path.mkdir(parents=True, exist_ok=True)

        mock_probe.side_effect = side_effect
        chosen, is_ephemeral = resolve_chroma_storage_path(
            primary_path=str(primary_dir),
            fallback_path=str(fallback_dir),
        )

    assert chosen == fallback_dir
    assert is_ephemeral is True


@pytest.mark.asyncio
async def test_chroma_store_persistence_and_dedup(tmp_path):
    store_dir = tmp_path / "chroma_persist"
    fallback_dir = tmp_path / "chroma_fallback"

    store1 = ChromaVectorStore(
        primary_path=str(store_dir),
        fallback_path=str(fallback_dir),
        collection_name="test_collection",
    )
    assert store1.is_ephemeral is False

    chunks = [
        Chunk(
            text="ChromaDB persists embeddings to disk using PersistentClient.",
            source="notes.pdf",
            chunk_index=0,
            doc_id="doc1",
        ),
        Chunk(
            text="all-MiniLM-L6-v2 produces 384-dimensional normalized vectors.",
            source="notes.pdf",
            chunk_index=1,
            doc_id="doc1",
        ),
    ]
    added_first = await store1.add_chunks(chunks)
    added_dup = await store1.add_chunks(chunks)
    assert added_first == 2
    assert added_dup == 0

    stats1 = store1.get_stats()
    assert stats1["document_count"] == 1
    assert stats1["chunk_count"] == 2
    assert stats1["last_updated"] is not None
    assert stats1["storage_path"] == str(store_dir)

    # Re-open PersistentClient on same path to confirm persistence
    store2 = ChromaVectorStore(
        primary_path=str(store_dir),
        fallback_path=str(fallback_dir),
        collection_name="test_collection",
    )
    stats2 = store2.get_stats()
    assert stats2["document_count"] == 1
    assert stats2["chunk_count"] == 2

    res = await store2.search("PersistentClient embeddings", k=3)
    assert res.success is True
    assert len(res.results) >= 1
    assert "ChromaDB" in res.results[0].text


# ── 3. Orchestrator Parallelism, Truncation & Max 2 Retries Tests ──────────────

@pytest.mark.asyncio
async def test_orchestrator_retry_loop_max_2_and_stream(tmp_path):
    store = ChromaVectorStore(
        primary_path=str(tmp_path / "c1"),
        fallback_path=str(tmp_path / "c2"),
        collection_name="orch_test",
    )

    mock_search_tool = MagicMock()
    mock_search_tool.search = AsyncMock(
        return_value=SearchResponse(
            query="rag",
            results=[
                SearchResult(
                    title="RAG Guide",
                    url="https://example.com/rag",
                    content="Retrieval augmented generation grounds LLMs in external facts." + ("z" * 400),
                    score=0.95,
                )
            ],
            success=True,
        )
    )
    search_llm = FakeLLM(invoke_responses=["RAG grounds LLMs in external facts [1]."] * 3)
    search_agent = SearchAgent(search_tool=mock_search_tool, llm=search_llm)
    reader_agent = ReaderAgent(vector_store=store, llm=FakeLLM())

    # Force low critic score twice to trigger max 2 retries, then pass on 3rd attempt
    low_json = json.dumps({
        "faithfulness": {"score": 0.2, "explanation": "Low."},
        "relevance": {"score": 0.3, "explanation": "Low."},
        "groundedness": {"score": 0.2, "explanation": "Low."},
        "consistency": {"score": 0.2, "explanation": "Low."},
        "hallucination_safety": {"score": 0.2, "explanation": "Low."},
        "summary": "Needs retry.",
    })
    high_json = json.dumps({
        "faithfulness": {"score": 0.95, "explanation": "High."},
        "relevance": {"score": 0.95, "explanation": "High."},
        "groundedness": {"score": 0.9, "explanation": "High."},
        "consistency": {"score": 0.9, "explanation": "High."},
        "hallucination_safety": {"score": 0.95, "explanation": "High."},
        "summary": "Passed.",
    })
    critic_agent = CriticAgent(llm=FakeLLM(invoke_responses=[low_json, low_json, high_json]))
    synth_llm = FakeLLM(stream_tokens=["RAG ", "combines ", "retrieval ", "and ", "generation."])

    orch = ResearchOrchestrator(
        vector_store=store,
        search_agent=search_agent,
        reader_agent=reader_agent,
        critic_agent=critic_agent,
        llm=synth_llm,
    )

    events = []
    async for ev, data in orch.stream_research("What is RAG?"):
        events.append((ev, data))

    event_names = [e[0] for e in events]
    retry_events = [d for e, d in events if e == "retry"]
    token_events = [d["content"] for e, d in events if e == "token"]
    done_events = [d for e, d in events if e == "done"]

    # Max 2 retries triggered
    assert len(retry_events) == 2
    assert retry_events[0]["attempt"] == 1
    assert retry_events[1]["attempt"] == 2
    # SearchAgent used max_results=3 and truncated 300-char snippets
    assert mock_search_tool.search.call_args.kwargs["max_results"] == 3
    assert "z" * 320 not in search_llm.recorded_prompts[0]
    assert "sources" in event_names
    assert "".join(token_events) == "RAG combines retrieval and generation."
    assert done_events == [{"total_latency_ms": done_events[0]["total_latency_ms"], "cached": False}]


# ── 4. API Security (401), Rate Limit, TTLCache & Invalidation Tests ───────────

@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "research_api_key", "super-secret-admin-key")
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "chroma_p"))
    monkeypatch.setattr(settings, "chroma_fallback_dir", str(tmp_path / "chroma_f"))
    monkeypatch.setattr(settings, "eval_output_path", str(Path("eval/benchmark_results.json")))
    api_main._research_cache.clear()
    api_main.limiter.reset()

    with TestClient(api_main.app) as client:
        yield client


def test_public_health_and_stats_and_admin_401(api_client):
    health = api_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    stats = api_client.get("/api/index/stats")
    assert stats.status_code == 200
    body = stats.json()
    for key in ("document_count", "chunk_count", "last_updated", "storage_path", "is_ephemeral"):
        assert key in body

    # Missing X-API-Key -> 401
    r1 = api_client.post("/api/ingest", json={"sources": ["https://example.com"]})
    assert r1.status_code == 401
    r2 = api_client.post("/api/evaluate", json={"mode": "quick"})
    assert r2.status_code == 401

    # Invalid X-API-Key -> 401
    r3 = api_client.post(
        "/api/ingest",
        headers={"X-API-Key": "wrong-key"},
        json={"sources": ["https://example.com"]},
    )
    assert r3.status_code == 401


def test_research_query_validation_cache_and_invalidation(api_client, monkeypatch):
    # Max 500 chars enforced
    too_long = "a" * 501
    bad = api_client.post("/api/research", json={"query": too_long})
    assert bad.status_code == 422

    call_counter = {"count": 0}

    async def fake_stream(query: str):
        call_counter["count"] += 1
        yield ("agent_status", {"agent": "search", "status": "done", "latency_ms": 120})
        yield ("agent_status", {"agent": "reader", "status": "done", "latency_ms": 15})
        yield ("agent_status", {"agent": "critic", "status": "done", "latency_ms": 80})
        yield (
            "critic_score",
            {
                "llm_score": 0.9,
                "verified_score": 0.85,
                "final_score": 0.88,
                "dimensions": {},
                "passed": True,
            },
        )
        yield ("sources", {"web": [{"title": "T", "url": "https://x.com", "snippet": "S", "score": 0.9}], "documents": []})
        yield ("agent_status", {"agent": "synthesizer", "status": "running", "latency_ms": None})
        yield ("token", {"content": "Cached answer test."})
        yield ("agent_status", {"agent": "synthesizer", "status": "done", "latency_ms": 50})
        yield ("done", {"total_latency_ms": 265, "cached": False})

    monkeypatch.setattr(api_main._orchestrator, "stream_research", fake_stream)
    monkeypatch.setattr(
        api_main._orchestrator,
        "ingest",
        AsyncMock(return_value={
            "total_sources": 1,
            "successful_sources": 1,
            "total_chunks_added": 3,
            "index_size": 3,
            "details": [{"source": "https://example.com", "success": True, "chunks_added": 3}],
        }),
    )

    # First call -> live (cached: false)
    r1 = api_client.post(
        "/api/research",
        headers={"X-Forwarded-For": "203.0.113.10"},
        json={"query": "What is LangGraph?"},
    )
    assert r1.status_code == 200
    ev1 = _parse_sse_frames(r1.text)
    assert ev1[-1] == ("done", {"total_latency_ms": 265, "cached": False})
    assert call_counter["count"] == 1

    # Second identical call (case/whitespace normalized) -> cache hit (cached: true)
    r2 = api_client.post(
        "/api/research",
        headers={"X-Forwarded-For": "203.0.113.10"},
        json={"query": "  what is langgraph?  "},
    )
    assert r2.status_code == 200
    ev2 = _parse_sse_frames(r2.text)
    assert ev2[-1][0] == "done"
    assert ev2[-1][1]["cached"] is True
    assert call_counter["count"] == 1

    # Successful POST /api/ingest clears research cache immediately
    ing = api_client.post(
        "/api/ingest",
        headers={"X-API-Key": "super-secret-admin-key"},
        json={"sources": ["https://example.com"]},
    )
    assert ing.status_code == 200

    # Third call -> cache invalidated, runs live again
    r3 = api_client.post(
        "/api/research",
        headers={"X-Forwarded-For": "203.0.113.10"},
        json={"query": "What is LangGraph?"},
    )
    assert r3.status_code == 200
    ev3 = _parse_sse_frames(r3.text)
    assert ev3[-1][1]["cached"] is False
    assert call_counter["count"] == 2


def test_research_rate_limit_respects_x_forwarded_for(api_client, monkeypatch):
    async def fast_stream(query: str):
        yield ("token", {"content": "ok"})
        yield ("done", {"total_latency_ms": 10, "cached": False})

    monkeypatch.setattr(api_main._orchestrator, "stream_research", fast_stream)

    ip_a = {"X-Forwarded-For": "198.51.100.7"}
    for idx in range(5):
        resp = api_client.post(
            "/api/research",
            headers=ip_a,
            json={"query": f"query number {idx}"},
        )
        assert resp.status_code == 200

    # 6th request within 1 minute from same X-Forwarded-For IP -> 429
    blocked = api_client.post(
        "/api/research",
        headers=ip_a,
        json={"query": "query number 6"},
    )
    assert blocked.status_code == 429

    # Different client IP behind proxy is not blocked
    other_ip = api_client.post(
        "/api/research",
        headers={"X-Forwarded-For": "198.51.100.8"},
        json={"query": "query from different user"},
    )
    assert other_ip.status_code == 200


# ── 5. Benchmark Scope & Latest Evaluation Tests ───────────────────────────────

def test_benchmark_30_questions_and_latest_endpoint(api_client):
    assert len(BENCHMARK_QUESTIONS) == 30
    assert len(get_benchmark_questions("quick")) == 5
    assert len(get_benchmark_questions("full")) == 30

    categories = {q["category"] for q in BENCHMARK_QUESTIONS}
    assert {"llm_agents", "rag", "transformers", "evaluation", "climate_science", "economics", "biology"} <= categories

    # _extract_contexts should not append final_answer
    evaluator = RAGASEvaluator(orchestrator=api_main._orchestrator)
    contexts = evaluator._extract_contexts({
        "final_answer": "SYNTHETIC_ANSWER_SHOULD_NOT_BE_CONTEXT",
        "retrieved_contexts": ["Actual retrieved snippet."],
        "sources": ["https://example.com"],
    })
    assert contexts == ["Actual retrieved snippet."]

    latest = api_client.get("/api/evaluate/latest")
    assert latest.status_code == 200
    payload = latest.json()
    assert payload["benchmark_info"]["total_questions"] == 30
    assert len(payload["questions"]) == 30


def test_static_frontend_served_without_shadowing_api(api_client):
    root_resp = api_client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers.get("content-type", "")
    assert "RESEARCH ASSISTANT" in root_resp.text

    health_resp = api_client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"
