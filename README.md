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

> A production-grade multi-agent research system combining real-time Tavily web search, persistent ChromaDB RAG, dual LLM + source cross-check Critic scoring, token-by-token Groq SSE streaming, and RAGAS evaluation in a single Docker container.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1-orange.svg)](https://langchain-ai.github.io/langgraph)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent-blue.svg)](https://www.trychroma.com)
[![RAGAS](https://img.shields.io/badge/RAGAS-Evaluation-purple.svg)](https://docs.ragas.io)

---

## Demo
#### 🚀 **[Try it live on Hugging Face Spaces](https://huggingface.co/spaces/bevinkatti/research-assistant)**

---

> Query: *"What memory mechanisms do LLM agents use?"*

```text
Execution Trace (6.4s total):
  ● SearchAgent  3.34s  — Tavily (max 3 results) + Groq synthesis
  ● ReaderAgent  0.42s  — ChromaDB (top-3 chunks) + Groq synthesis
  ● CriticAgent  1.61s  — LLM 0.89 | Verified 0.77 -> Final 0.84 (PASS)
  ● Synthesizer  1.03s  — Token-by-token Groq SSE stream
```

---

## Architecture

```text
Next.js 14 Static Export (frontend/out/) ──► FastAPI /api/* (port 7860)
                                                  │  slowapi (5/min/IP) · TTLCache · X-API-Key
                                                  ▼
                                  ResearchOrchestrator (LangGraph)
                                    ├── SearchAgent (Tavily) ∥ ReaderAgent (ChromaDB)
                                    ├── CriticAgent (5-dim LLM ∥ deterministic cross-check)
                                    │      └─ score < 0.6 & retries < 2 ──► refine & loop
                                    └── Synthesizer (Groq async token streaming over SSE)
```

- **Honest Persistence**: Probes `/data/chroma` at startup; falls back to `/tmp/chroma` with `is_ephemeral: true` and a persistent UI warning banner if unmounted.
- **Independent Verification**: Blends 5-dimension Groq scoring (`0.6`) with deterministic noun-phrase overlap and regex numeric checks (`0.4`).
- **Zero Cold-Start & Zero Leaked Keys**: Pre-caches `all-MiniLM-L6-v2` in Docker (`HF_HOME`), warm-loads in `lifespan`, and stores admin `X-API-Key` only in browser `sessionStorage`.
- **Safe SSE Caching**: Caches completed payload dicts (`TTLCache(50, 300s)`) and invalidates immediately on every `POST /api/ingest`.

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Orchestration | LangGraph 1.1 | Parallel agent execution + max-2 conditional retry loop |
| LLM & Search | Groq + Tavily API | Free-tier prompt-budgeted inference, streaming & web search |
| Embeddings & Vector Store | `all-MiniLM-L6-v2` + ChromaDB | 384-dim cosine retrieval (`512` chars, `50` overlap) |
| Ingestion | `pypdf` + `BeautifulSoup` | PDF file/bytes & web article extraction |
| Backend & Security | FastAPI + `slowapi` + `cachetools` | `/api/*` SSE endpoints, `5/min/IP` rate limit, `X-API-Key` auth |
| Frontend | Next.js 14 (Static Export) + KaTeX | Midnight Slate 3-tab UI served directly by FastAPI |
| Evaluation | RAGAS | 30-question benchmark (faithfulness, relevancy, context recall) |
| Observability & Deploy | `structlog` + `tenacity` + Docker | JSON latency logs, exponential retries, UID 1000 container on `7860` |

---

## Benchmark Results

Evaluated across **30 questions**: 20 core AI/ML questions (`llm_agents`, `rag`, `transformers`, `evaluation`) and a 10-question cross-domain set (`climate_science`, `economics`, `biology`).

| Metric | Score |
|--------|-------|
| **Faithfulness** | 0.984 |
| **Answer Relevancy** | 0.923 |
| **Context Recall** | 0.875 |
| **Overall RAGAS** | **0.927** |

| Category | Questions | Overall | Avg Latency |
|----------|-----------|---------|-------------|
| LLM Agents | 5 | 0.940 | ~7.2s |
| RAG Systems | 5 | 0.930 | ~7.5s |
| Transformers | 5 | 0.910 | ~7.1s |
| Evaluation | 5 | 0.920 | ~7.3s |
| Climate / Economics / Biology | 4 / 3 / 3 | Pending offline eval | — |

> Benchmark covers AI/ML research topics (LLM agents, RAG, transformers, evaluation) alongside a 10-question cross-domain set. Performance on other specialised domains may vary.

Run the full 30-question offline benchmark (rate-limit paced) to update `eval/benchmark_results.json`:

```bash
python eval/run_benchmark.py --mode full --pace 2.5
```

---

## Project Structure

```text
multi-agent-research-assistant/
├── agents/          # search_agent.py, reader_agent.py, critic_agent.py, orchestrator.py
├── tools/           # chroma_store.py, pdf_loader.py, web_search.py
├── evaluation/      # ragas_eval.py (30-question RAGAS evaluator)
├── eval/            # run_benchmark.py & benchmark_results.json
├── api/main.py      # FastAPI server (/api/* + static frontend on port 7860)
├── frontend/        # Next.js 14 App Router static export (frontend/out/)
├── tests/           # Pytest unit & integration suite
├── config.py        # Pydantic BaseSettings
├── logger.py        # structlog JSON logger
└── Dockerfile       # Multi-stage Node 20 + Python 3.11 (UID 1000)
```

---

## Local Setup

### Quickest (Docker)

```bash
cp .env.example .env            # Add GROQ_API_KEY, TAVILY_API_KEY, RESEARCH_API_KEY
docker compose up --build       # Runs UI + API at http://localhost:7860
```

### Manual (Python + Node)

```bash
# 1. Backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env            # Add GROQ_API_KEY, TAVILY_API_KEY, RESEARCH_API_KEY

# 2. Frontend static build
cd frontend && npm ci && npm run build && cd ..

# 3. Start server (serves both UI and /api/*)
uvicorn api.main:app --host 0.0.0.0 --port 7860
```

Open **http://localhost:7860** for the app and **http://localhost:7860/docs** for the API docs.

---

## API Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `GET` | `/api/health` | Public | Health check, active model, index size, uptime |
| `GET` | `/api/index/stats` | Public | `document_count`, `chunk_count`, `last_updated`, `storage_path`, `is_ephemeral` |
| `POST` | `/api/research` | Public (`5/min/IP`) | SSE stream (`agent_status`, `critic_score`, `retry`, `sources`, `token`, `done`) |
| `GET` | `/api/evaluate/latest` | Public | Pre-computed 30-question benchmark report JSON |
| `POST` | `/api/ingest` | `X-API-Key` | Multipart PDF upload or JSON URLs (clears research cache) |
| `POST` | `/api/evaluate` | `X-API-Key` | SSE streaming RAGAS eval (`mode: "quick"` or `"full"`) |

```bash
curl -N -X POST http://localhost:7860/api/research \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Flash Attention reduce transformer memory usage?"}'
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

*Built as a portfolio project demonstrating production multi-agent system design.*  
*Abhishek Bevinkatti*

---
Query Box![Query](Demos/1.png)  

Multi Agent Pipeline![Multi Agent Pipeline](Demos/2.png)  

Answer With Sources !![Answer with Sources](Demos/3.png)
