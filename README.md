---
title: Multi Agent Research Assistant
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
# ⬡ Multi-Agent AI Research Assistant

> A production-grade multi-agent research system combining real-time Tavily web search, persistent ChromaDB RAG, dual LLM + deterministic source cross-check Critic scoring, token-by-token Groq SSE streaming, and RAGAS evaluation in a single Docker container.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1-orange.svg)](https://langchain-ai.github.io/langgraph)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent-blue.svg)](https://www.trychroma.com)
[![RAGAS](https://img.shields.io/badge/RAGAS-Evaluation-purple.svg)](https://docs.ragas.io)

---

## Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                Next.js 14 Static Export (frontend/out/)                   │
│       Research (Live SSE) · Documents (Admin Key) · Evaluation            │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │ Same-origin HTTP / SSE (port 7860)
                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                        FastAPI Backend (/api/*)                           │
│   · slowapi IP rate limit (5/min, X-Forwarded-For) + 500-char max query   │
│   · TTLCache (50 entries, 300s) with synthetic SSE replay & ingest clear  │
│   · Admin X-API-Key (hmac.compare_digest) for /api/ingest & /api/evaluate │
│   · Lifespan warm-up: all-MiniLM-L6-v2 + ChromaDB /data/chroma probe      │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │
                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                  ResearchOrchestrator (LangGraph StateGraph)              │
│                                                                           │
│   ┌───────────────────────────────────────────────────────────────────┐   │
│   │  1. parallel_research (asyncio.gather)                            │   │
│   │     ├── SearchAgent: Tavily (max 3 results, <=300c) + Groq        │   │
│   │     └── ReaderAgent: ChromaDB (top-k=3, <=400c)   + Groq        │   │
│   └──────────────────────────────┬────────────────────────────────────┘   │
│                                  ▼                                        │
│   ┌───────────────────────────────────────────────────────────────────┐   │
│   │  2. critic (asyncio.gather)                                       │   │
│   │     ├── 5-dim LLM JSON judge (<=500c agent summaries)             │   │
│   │     └── Deterministic heuristic cross-check vs raw chunks/snippets │   │
│   │     └── Final = 0.6 * LLM Score + 0.4 * Verified Score            │   │
│   └──────────────────────────────┬────────────────────────────────────┘   │
│                                  │                                        │
│         score < 0.6 & retries < 2├──► refine_retry ──► loop to step 1    │
│                                  ▼                                        │
│   ┌───────────────────────────────────────────────────────────────────┐   │
│   │  3. Synthesizer (Groq async token streaming over SSE)             │   │
│   └───────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────────────────┘
```

### Key Production Guarantees

- **Honest Storage Fallback (`tools/chroma_store.py`)**: On FastAPI startup, the app probes `/data/chroma` for write access. If mounted and writable, `is_ephemeral = false`; otherwise it falls back to `/tmp/chroma`, logs a `structlog` warning, sets `is_ephemeral = true`, and displays a persistent amber banner in the UI.
- **Independent Verification (`agents/critic_agent.py`)**: Every Critic pass runs a deterministic noun-phrase overlap check and regex numeric claim cross-check against raw Tavily snippets and ChromaDB chunks concurrently alongside the 5-dimension Groq judge, reporting **LLM Score** and **Verified Score** separately.
- **Zero Client-Side Secret Leakage**: `RESEARCH_API_KEY` is never compiled into `NEXT_PUBLIC_*` variables. Admin keys are entered at runtime in the browser and held only in `sessionStorage` for `X-API-Key` requests.
- **Zero Cold-Start Embedding Latency**: `all-MiniLM-L6-v2` is pre-cached during Docker build (`HF_HOME=/app/.cache/huggingface`) and warm-loaded inside FastAPI's `lifespan` manager at boot.

---

## Benchmark Scope & Results

The evaluation suite (`evaluation/ragas_eval.py`) spans **30 questions**:
- **20 core AI/ML questions** across `llm_agents`, `rag`, `transformers`, and `evaluation`
- **10 cross-domain questions** across `climate_science` (4), `economics` (3), and `biology` (3)

### Core 20-Question Baseline Summary

| Metric | Score |
|--------|-------|
| **Faithfulness** | 0.984 |
| **Answer Relevancy** | 0.923 |
| **Context Recall** | 0.875 |
| **Overall RAGAS** | **0.927** |

### Category Breakdown (`eval/benchmark_results.json`)

| Category | Questions | Overall Score | Avg Latency |
|----------|-----------|---------------|-------------|
| LLM Agents | 5 | 0.940 | 7.2s |
| RAG | 5 | 0.930 | 7.5s |
| Transformers | 5 | 0.910 | 7.1s |
| Evaluation | 5 | 0.920 | 7.3s |
| Climate Science | 4 | Pending offline eval | — |
| Economics | 3 | Pending offline eval | — |
| Biology | 3 | Pending offline eval | — |

> Benchmark covers AI/ML research topics (LLM agents, RAG, transformers, evaluation) alongside a 10-question cross-domain set. Performance on other specialised domains may vary.

Run the full 30-question offline benchmark (paced for Groq free-tier RPM/TPD limits) and regenerate `eval/benchmark_results.json`:

```bash
python eval/run_benchmark.py --mode full --pace 2.5
```

---

## Deploying to Hugging Face Spaces (Docker SDK)

1. Create a new Hugging Face Space with **SDK: Docker** (uses `app_port: 7860` from this README's YAML frontmatter and the multi-stage `Dockerfile`).
2. Push this repository to your Space.
3. In **Space Settings → Variables and secrets**, add these **Secrets**:
   - `GROQ_API_KEY` — from [console.groq.com](https://console.groq.com)
   - `TAVILY_API_KEY` — from [app.tavily.com](https://app.tavily.com)
   - `RESEARCH_API_KEY` — your chosen admin secret for `/api/ingest` and `/api/evaluate`
4. In **Space Settings → Persistent Storage**, attach storage mounted at `/data` (required for ChromaDB persistence across Space restarts; without it, the app falls back to `/tmp/chroma` and displays an ephemeral session warning).
5. After the Space boots (and after restarting the Space following a document upload), verify ChromaDB persistence via:

```bash
curl https://<your-space-host>/api/index/stats
```

Confirm `"is_ephemeral": false`, `"storage_path": "/data/chroma"`, and that `"document_count"` and `"chunk_count"` remain preserved across restarts.

---

## Local Development

```bash
# 1. Python backend environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env            # Add GROQ_API_KEY, TAVILY_API_KEY, RESEARCH_API_KEY

# 2. Build static frontend
cd frontend
npm ci
npm run build
cd ..

# 3. Start unified FastAPI + static UI server on port 7860
uvicorn api.main:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` for the web UI and `http://localhost:7860/api/health` for the health endpoint.

### Running Tests

```bash
python -m pytest tests/ -v
```

---

## API Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `GET` | `/api/health` | Public | Health check, active LLM model, index stats, uptime |
| `GET` | `/api/index/stats` | Public | `document_count`, `chunk_count`, `last_updated`, `storage_path`, `is_ephemeral` |
| `POST` | `/api/research` | Public (5/min/IP) | SSE stream (`agent_status`, `critic_score`, `retry`, `sources`, `token`, `done`, `error`) |
| `GET` | `/api/evaluate/latest` | Public | Pre-computed 30-question benchmark JSON |
| `POST` | `/api/ingest` | `X-API-Key` | Multipart PDF upload or JSON URLs; invalidates research cache |
| `POST` | `/api/evaluate` | `X-API-Key` | SSE streaming RAGAS evaluation (`mode: "quick"` or `"full"`) |
