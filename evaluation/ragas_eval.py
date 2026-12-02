# ============================================================
# evaluation/ragas_eval.py
#
# RAGAS evaluation pipeline with:
# - 30-question benchmark dataset (20 core AI/ML + 10 cross-domain)
# - RAGAS metrics: faithfulness, answer_relevancy, context_recall
# - Category-level and overall breakdown
# - Real retrieved contexts from SearchAgent + ReaderAgent (never self-referential)
# - Optional async progress callback for SSE streaming
# ============================================================

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_recall, faithfulness

from agents.orchestrator import ResearchOrchestrator
from config import settings
from logger import configure_logging, get_logger

logger = get_logger(__name__)


# ── Benchmark Dataset (30 Questions: 20 Core AI/ML + 10 Cross-Domain) ─────────

BENCHMARK_QUESTIONS = [
    # --- Category 1: LLM Agents (5 questions) ---
    {
        "question": "What are the main components of an LLM-based autonomous agent?",
        "ground_truth": (
            "An LLM-based autonomous agent consists of four main components: "
            "planning (task decomposition and reflection), memory (short-term and long-term), "
            "tools (external APIs, search, calculators), and action (execution of decisions). "
            "The LLM serves as the agent's brain, coordinating all components."
        ),
        "category": "llm_agents",
    },
    {
        "question": "How do LLM agents use memory to retain information across interactions?",
        "ground_truth": (
            "LLM agents use multiple memory types: in-context storage (within the context window), "
            "external vector databases for long-term retrieval, entity memory for structured facts, "
            "and episodic memory stored as natural language in databases like the memory stream "
            "used in generative agents."
        ),
        "category": "llm_agents",
    },
    {
        "question": "What is chain-of-thought prompting and why does it improve agent reasoning?",
        "ground_truth": (
            "Chain-of-thought prompting instructs LLMs to produce intermediate reasoning steps "
            "before giving a final answer. It improves performance on complex tasks by forcing "
            "the model to decompose problems, reduces hallucination, and produces auditable "
            "reasoning traces that can be verified."
        ),
        "category": "llm_agents",
    },
    {
        "question": "What is the ReAct framework for LLM agents?",
        "ground_truth": (
            "ReAct combines reasoning and acting in LLM agents. The agent alternates between "
            "Thought (reasoning about what to do), Action (calling a tool or API), and "
            "Observation (processing the tool result). This loop continues until the agent "
            "reaches a final answer, enabling grounded, verifiable decision-making."
        ),
        "category": "llm_agents",
    },
    {
        "question": "How does planning work in LLM-based multi-agent systems?",
        "ground_truth": (
            "Planning in LLM agents involves task decomposition (breaking goals into subtasks), "
            "subgoal generation, and reflection/refinement based on outcomes. Techniques include "
            "Tree of Thoughts, least-to-most prompting, and self-reflection loops where the agent "
            "critiques and improves its own outputs."
        ),
        "category": "llm_agents",
    },

    # --- Category 2: RAG Systems (5 questions) ---
    {
        "question": "What is retrieval augmented generation (RAG) and how does it work?",
        "ground_truth": (
            "RAG combines a retrieval system with a language model. Given a query, it retrieves "
            "relevant documents from a vector store using semantic similarity, then passes those "
            "documents as context to an LLM to generate a grounded answer. This reduces "
            "hallucination and allows the model to use up-to-date or private knowledge."
        ),
        "category": "rag",
    },
    {
        "question": "What is the role of chunking in RAG pipelines?",
        "ground_truth": (
            "Chunking splits long documents into smaller segments before embedding. This is "
            "necessary because embedding models have token limits and because smaller chunks "
            "produce more focused embeddings. Overlapping chunks prevent loss of context at "
            "boundaries. Chunk size is a critical hyperparameter: too small loses context, "
            "too large dilutes relevance signals."
        ),
        "category": "rag",
    },
    {
        "question": "How does FAISS enable efficient similarity search for RAG?",
        "ground_truth": (
            "FAISS (Facebook AI Similarity Search) uses approximate nearest neighbor algorithms "
            "to search high-dimensional embedding spaces efficiently. It supports IndexFlatL2 "
            "for exact search and IVF/HNSW for approximate search at scale. For RAG, vectors "
            "are L2-normalized and searched via inner product (equivalent to cosine similarity) "
            "to rank chunks by semantic relevance to the query."
        ),
        "category": "rag",
    },
    {
        "question": "What are the main failure modes of RAG systems?",
        "ground_truth": (
            "Main RAG failure modes include: retrieval failure (wrong chunks retrieved due to "
            "poor embeddings or chunking), context overflow (too many chunks exceed context window), "
            "faithfulness failure (LLM ignores retrieved context and hallucinates), and "
            "relevance failure (retrieved content is topically related but doesn't answer the query)."
        ),
        "category": "rag",
    },
    {
        "question": "What is the difference between dense and sparse retrieval in RAG?",
        "ground_truth": (
            "Dense retrieval uses neural embeddings (like sentence-transformers) to represent "
            "queries and documents as vectors, enabling semantic matching. Sparse retrieval uses "
            "term-frequency methods like BM25, which match exact keywords. Hybrid approaches "
            "combine both: dense retrieval catches semantic similarity while sparse retrieval "
            "catches exact term matches, generally outperforming either alone."
        ),
        "category": "rag",
    },

    # --- Category 3: Transformers & Attention (5 questions) ---
    {
        "question": "How does the self-attention mechanism work in transformers?",
        "ground_truth": (
            "Self-attention computes attention scores between all pairs of tokens in a sequence. "
            "Each token is projected into Query, Key, and Value vectors. Attention weights are "
            "computed as softmax(QK^T / sqrt(d_k)), then applied to Values. This allows each "
            "token to attend to all others, capturing long-range dependencies that RNNs struggle with."
        ),
        "category": "transformers",
    },
    {
        "question": "What is multi-head attention and why is it used?",
        "ground_truth": (
            "Multi-head attention runs the attention mechanism h times in parallel with different "
            "learned projections (heads). Each head can attend to different aspects of the input "
            "(syntax, semantics, coreference). The outputs are concatenated and projected. "
            "This gives the model richer representational capacity than single-head attention."
        ),
        "category": "transformers",
    },
    {
        "question": "What problem do positional encodings solve in transformers?",
        "ground_truth": (
            "Transformers process all tokens simultaneously (unlike RNNs which process sequentially), "
            "so they have no inherent notion of token order. Positional encodings add position "
            "information to token embeddings using sine/cosine functions (original paper) or "
            "learned embeddings (BERT). Without them, the model treats input as a bag of words."
        ),
        "category": "transformers",
    },
    {
        "question": "What is the difference between encoder-only, decoder-only, and encoder-decoder transformers?",
        "ground_truth": (
            "Encoder-only models (BERT) produce bidirectional representations, suited for "
            "classification and retrieval. Decoder-only models (GPT) generate text autoregressively "
            "using causal attention, suited for generation tasks. Encoder-decoder models (T5, BART) "
            "use the encoder for input understanding and decoder for output generation, suited for "
            "translation and summarization."
        ),
        "category": "transformers",
    },
    {
        "question": "How does flash attention improve transformer efficiency?",
        "ground_truth": (
            "Flash Attention reorders the attention computation to minimize reads and writes to "
            "GPU HBM (high-bandwidth memory). Standard attention materializes the full NxN "
            "attention matrix in HBM (O(N^2) memory). Flash Attention uses tiling to compute "
            "attention in SRAM blocks, reducing memory to O(N) and achieving 2-4x speedup "
            "without approximation."
        ),
        "category": "transformers",
    },

    # --- Category 4: LLM Evaluation (5 questions) ---
    {
        "question": "What is RAGAS and what metrics does it provide for evaluating RAG systems?",
        "ground_truth": (
            "RAGAS (Retrieval Augmented Generation Assessment) is a framework for evaluating RAG "
            "pipelines without human labels. Its core metrics are: faithfulness (are claims "
            "supported by retrieved context?), answer relevancy (does the answer address the "
            "question?), context precision (are retrieved chunks relevant?), and context recall "
            "(does retrieved context cover the ground truth?)."
        ),
        "category": "evaluation",
    },
    {
        "question": "What is hallucination in LLMs and how can it be detected?",
        "ground_truth": (
            "Hallucination occurs when an LLM generates plausible-sounding but factually incorrect "
            "or unsupported content. Detection methods include: faithfulness scoring (checking if "
            "claims are supported by source documents), self-consistency checks (sampling multiple "
            "outputs and measuring agreement), and NLI-based entailment (checking if the answer "
            "is entailed by retrieved context)."
        ),
        "category": "evaluation",
    },
    {
        "question": "What is the difference between faithfulness and answer relevancy in RAG evaluation?",
        "ground_truth": (
            "Faithfulness measures whether the generated answer is factually grounded in the "
            "retrieved context — it penalizes claims not supported by the context. Answer relevancy "
            "measures whether the answer actually addresses the user's question — it penalizes "
            "answers that are factually correct but off-topic. Both are needed: a faithful but "
            "irrelevant answer is useless; a relevant but unfaithful answer is dangerous."
        ),
        "category": "evaluation",
    },
    {
        "question": "How does LLM-as-a-judge work for evaluating AI outputs?",
        "ground_truth": (
            "LLM-as-a-judge uses a powerful LLM (like GPT-4) to evaluate the quality of outputs "
            "from another model. The judge receives a rubric, the input, and the output, then "
            "scores along defined criteria. It correlates well with human judgments at lower cost. "
            "Key risks include positional bias (favoring first response), verbosity bias, and "
            "self-enhancement bias (favoring outputs from the same model family)."
        ),
        "category": "evaluation",
    },
    {
        "question": "What is context recall in RAG evaluation and how is it computed?",
        "ground_truth": (
            "Context recall measures whether the retrieved chunks contain the information needed "
            "to answer the question, as determined by comparing retrieved context against a "
            "ground-truth answer. It is computed by checking what fraction of the ground truth "
            "statements can be attributed to the retrieved context using NLI or LLM-based "
            "entailment scoring."
        ),
        "category": "evaluation",
    },

    # --- Category 5: Cross-Domain — Climate Science (4 questions) ---
    {
        "question": "How does ocean acidification affect marine calcifying organisms like corals and shellfish?",
        "ground_truth": (
            "As the ocean absorbs atmospheric CO2, seawater reacts with water to form carbonic acid, "
            "lowering pH and reducing carbonate ion availability. Marine calcifiers such as corals, "
            "oysters, and pteropods rely on carbonate ions to build calcium carbonate shells and "
            "skeletons, making calcification harder and increasing shell dissolution."
        ),
        "category": "climate_science",
    },
    {
        "question": "What is the albedo feedback loop in Arctic climate change?",
        "ground_truth": (
            "Ice-albedo feedback is a positive climate feedback loop: bright sea ice and snow "
            "reflect most incoming solar radiation back to space, whereas darker open ocean absorbs "
            "much more heat. As warming melts Arctic sea ice, lower surface albedo causes greater "
            "solar absorption, amplifying regional warming and accelerating further ice loss."
        ),
        "category": "climate_science",
    },
    {
        "question": "What is the difference between Scope 1, Scope 2, and Scope 3 greenhouse gas emissions?",
        "ground_truth": (
            "Under the GHG Protocol, Scope 1 covers direct emissions from owned or controlled sources "
            "(e.g., company vehicles or furnaces), Scope 2 covers indirect emissions from purchased "
            "electricity, steam, heating, and cooling, and Scope 3 covers all other indirect value-chain "
            "emissions such as supplier production, business travel, and product end-of-life use."
        ),
        "category": "climate_science",
    },
    {
        "question": "How does thawing permafrost accelerate global warming?",
        "ground_truth": (
            "Permafrost soils store vast amounts of frozen organic carbon. When permafrost thaws, "
            "microbes decompose that organic matter and release carbon dioxide and methane into the "
            "atmosphere, creating a positive feedback loop that increases radiative forcing and warming."
        ),
        "category": "climate_science",
    },

    # --- Category 6: Cross-Domain — Economics (3 questions) ---
    {
        "question": "How do central bank interest rate hikes reduce inflation and what are the trade-offs?",
        "ground_truth": (
            "Raising policy interest rates increases borrowing costs for households and businesses, "
            "cooling aggregate demand, investment, and credit growth to ease price pressures. "
            "The primary trade-off is slower GDP growth, higher unemployment, and potential financial "
            "stress on indebted borrowers or banks."
        ),
        "category": "economics",
    },
    {
        "question": "What is the difference between comparative advantage and absolute advantage in international trade?",
        "ground_truth": (
            "Absolute advantage means a country can produce a good using fewer total inputs or at lower "
            "resource cost than another. Comparative advantage means a country can produce a good at "
            "a lower opportunity cost relative to other goods, meaning mutually beneficial trade is "
            "possible even if one country holds an absolute advantage in every good."
        ),
        "category": "economics",
    },
    {
        "question": "What is quantitative tightening and how does it affect bond yields and liquidity?",
        "ground_truth": (
            "Quantitative tightening (QT) occurs when a central bank shrinks its balance sheet by "
            "allowing maturing bonds to roll off without reinvestment or selling assets outright. "
            "It drains banking-system reserves and reduces demand for long-duration securities, "
            "putting upward pressure on bond yields and tightening financial liquidity."
        ),
        "category": "economics",
    },

    # --- Category 7: Cross-Domain — Biology (3 questions) ---
    {
        "question": "How does CRISPR-Cas9 achieve targeted genome editing?",
        "ground_truth": (
            "CRISPR-Cas9 uses a programmable guide RNA (gRNA) complementary to a target DNA sequence "
            "adjacent to a protospacer adjacent motif (PAM) to direct the Cas9 endonuclease to a specific "
            "genomic locus, where Cas9 introduces a double-strand break repaired via non-homologous end "
            "joining (NHEJ) or homology-directed repair (HDR)."
        ),
        "category": "biology",
    },
    {
        "question": "What is the role of mRNA and lipid nanoparticles in mRNA vaccines?",
        "ground_truth": (
            "In mRNA vaccines, synthetic mRNA encodes a viral antigen such as the SARS-CoV-2 spike "
            "protein so host ribosomes translate it and trigger an immune response. Lipid nanoparticles "
            "(LNPs) encapsulate the fragile mRNA, protect it from ribonuclease degradation, and promote "
            "cellular uptake and endosomal escape into the cytoplasm."
        ),
        "category": "biology",
    },
    {
        "question": "How does mitochondrial ATP synthesis work via oxidative phosphorylation?",
        "ground_truth": (
            "During oxidative phosphorylation, electrons from NADH and FADH2 pass along the inner "
            "mitochondrial electron transport chain, pumping protons into the intermembrane space to "
            "create an electrochemical proton gradient. Protons flow back into the matrix through "
            "ATP synthase, driving phosphorylation of ADP into ATP."
        ),
        "category": "biology",
    },
]

# Representative 5-question subset across categories for fast UI evaluation ("quick" mode)
QUICK_BENCHMARK_INDICES = [0, 5, 10, 15, 20]


def get_benchmark_questions(mode: str = "full") -> list[dict]:
    """Return either the 5-question cross-category quick set or all 30 questions."""
    if mode == "quick":
        return [BENCHMARK_QUESTIONS[i] for i in QUICK_BENCHMARK_INDICES]
    return list(BENCHMARK_QUESTIONS)


# ── Per-Question Result Schema ─────────────────────────────────────────────────

@dataclass
class QuestionResult:
    """Stores all data for a single benchmark question."""
    question_id: int
    question: str
    category: str
    ground_truth: str
    generated_answer: str
    retrieved_contexts: list[str]
    faithfulness_score: Optional[float] = None
    answer_relevancy_score: Optional[float] = None
    context_recall_score: Optional[float] = None
    overall_score: Optional[float] = None
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "category": self.category,
            "ground_truth": self.ground_truth,
            "generated_answer": self.generated_answer[:500],
            "scores": {
                "faithfulness": self.faithfulness_score,
                "answer_relevancy": self.answer_relevancy_score,
                "context_recall": self.context_recall_score,
                "overall": self.overall_score,
            },
            "latency_ms": self.latency_ms,
            "success": self.success,
            "error": self.error,
        }


# ── Evaluation Pipeline ────────────────────────────────────────────────────────

ProgressCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class RAGASEvaluator:
    """Runs the 30-question (or 5-question quick) benchmark and scores with RAGAS."""

    DOMAIN_DISCLAIMER = (
        "Benchmark covers AI/ML research topics (LLM agents, RAG, transformers, evaluation) "
        "alongside a 10-question cross-domain set. Performance on other specialised domains may vary."
    )

    def __init__(
        self,
        orchestrator: Optional[ResearchOrchestrator] = None,
        output_path: Optional[str] = None,
    ):
        self._orchestrator = orchestrator or ResearchOrchestrator()
        self._output_path = Path(output_path or settings.eval_output_path)
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._ragas_llm: Optional[ChatGroq] = None

        logger.info(
            "ragas_evaluator_initialized",
            questions=len(BENCHMARK_QUESTIONS),
            output=str(self._output_path),
        )

    def _get_ragas_llm(self) -> ChatGroq:
        if self._ragas_llm is None:
            if not settings.groq_api_key:
                raise ValueError("GROQ_API_KEY is required for RAGAS scoring.")
            self._ragas_llm = ChatGroq(
                api_key=settings.groq_api_key,
                model=settings.groq_model_name,
                temperature=0.0,
            )
        return self._ragas_llm

    async def run_benchmark(
        self,
        questions: Optional[list[dict]] = None,
        max_concurrent: int = 1,
        skip_ragas: bool = False,
        pace_seconds: float = 0.0,
        save_report: bool = True,
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict:
        questions = questions or BENCHMARK_QUESTIONS
        total = len(questions)
        logger.info("benchmark_started", total_questions=total)
        pipeline_start = time.perf_counter()

        if on_progress:
            await on_progress("start", {"total_questions": total})

        question_results = await self._run_all_questions(
            questions,
            max_concurrent=max_concurrent,
            pace_seconds=pace_seconds,
            on_progress=on_progress,
        )

        if not skip_ragas:
            if on_progress:
                await on_progress(
                    "scoring",
                    {"status": "running", "message": "Computing RAGAS metrics..."},
                )
            question_results = await self._score_with_ragas(question_results)

        report = self._build_report(question_results, pipeline_start)

        if save_report:
            self._save_report(report)

        if on_progress:
            await on_progress("complete", report)

        logger.info(
            "benchmark_complete",
            total_questions=total,
            successful=report["summary"]["successful_questions"],
            overall_score=report["summary"].get("overall_ragas_score"),
        )
        return report

    async def _run_all_questions(
        self,
        questions: list[dict],
        max_concurrent: int,
        pace_seconds: float = 0.0,
        on_progress: Optional[ProgressCallback] = None,
    ) -> list[QuestionResult]:
        results: list[QuestionResult] = []
        total = len(questions)

        # Sequential pacing protects Groq/Tavily free-tier RPM limits
        if max_concurrent <= 1:
            for idx, q in enumerate(questions):
                if on_progress:
                    await on_progress(
                        "progress",
                        {
                            "index": idx + 1,
                            "total": total,
                            "question": q["question"],
                            "category": q.get("category", "general"),
                            "status": "running",
                            "latency_ms": None,
                        },
                    )
                res = await self._run_single_question(idx, q)
                results.append(res)
                if on_progress:
                    await on_progress(
                        "progress",
                        {
                            "index": idx + 1,
                            "total": total,
                            "question": q["question"],
                            "category": q.get("category", "general"),
                            "status": "done" if res.success else "failed",
                            "latency_ms": res.latency_ms,
                        },
                    )
                status = "OK" if res.success else "FAIL"
                print(
                    f"  [{idx+1:02d}/{total}] {status} "
                    f"Q{res.question_id}: {res.question[:55]}... ({res.latency_ms:.0f}ms)"
                )
                if pace_seconds > 0 and idx < total - 1:
                    await asyncio.sleep(pace_seconds)
            return results

        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_one(idx: int, q: dict) -> QuestionResult:
            async with semaphore:
                return await self._run_single_question(idx, q)

        tasks = [run_one(i, q) for i, q in enumerate(questions)]
        for i, coro in enumerate(asyncio.as_completed(tasks)):
            res = await coro
            results.append(res)
            if on_progress:
                await on_progress(
                    "progress",
                    {
                        "index": i + 1,
                        "total": total,
                        "question": res.question,
                        "category": res.category,
                        "status": "done" if res.success else "failed",
                        "latency_ms": res.latency_ms,
                    },
                )

        results.sort(key=lambda r: r.question_id)
        return results

    async def _run_single_question(self, idx: int, q: dict) -> QuestionResult:
        start = time.perf_counter()
        question = q["question"]
        logger.info("eval_question_started", idx=idx, question=question[:60])

        try:
            result = await self._orchestrator.run(question)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            contexts = self._extract_contexts(result)

            return QuestionResult(
                question_id=idx,
                question=question,
                category=q.get("category", "general"),
                ground_truth=q["ground_truth"],
                generated_answer=result.get("final_answer", ""),
                retrieved_contexts=contexts,
                latency_ms=latency_ms,
                success=bool(result.get("final_answer")),
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error("eval_question_failed", idx=idx, error=str(exc))
            return QuestionResult(
                question_id=idx,
                question=question,
                category=q.get("category", "general"),
                ground_truth=q["ground_truth"],
                generated_answer="",
                retrieved_contexts=[],
                latency_ms=latency_ms,
                success=False,
                error=str(exc),
            )

    def _extract_contexts(self, orchestrator_result: dict) -> list[str]:
        """
        Extract real retrieved Tavily snippets and ChromaDB chunks.
        Never includes final_answer to avoid circular faithfulness inflation.
        """
        contexts = [
            c.strip()
            for c in orchestrator_result.get("retrieved_contexts", [])
            if isinstance(c, str) and c.strip()
        ]
        if contexts:
            return contexts
        sources = [
            f"Source: {s}"
            for s in orchestrator_result.get("sources", [])[:3]
            if s
        ]
        return sources if sources else ["No context retrieved."]

    async def _score_with_ragas(
        self,
        results: list[QuestionResult],
    ) -> list[QuestionResult]:
        successful = [r for r in results if r.success and r.generated_answer]
        if not successful:
            logger.warning("no_successful_results_to_score")
            return results

        logger.info("ragas_scoring_started", count=len(successful))
        try:
            dataset = Dataset.from_dict({
                "question": [r.question for r in successful],
                "answer": [r.generated_answer for r in successful],
                "contexts": [r.retrieved_contexts for r in successful],
                "ground_truth": [r.ground_truth for r in successful],
            })
            scores_df = await asyncio.to_thread(self._run_ragas_sync, dataset)

            for i, result in enumerate(successful):
                if i < len(scores_df):
                    row = scores_df.iloc[i]
                    result.faithfulness_score = self._safe_float(row.get("faithfulness"))
                    result.answer_relevancy_score = self._safe_float(row.get("answer_relevancy"))
                    result.context_recall_score = self._safe_float(row.get("context_recall"))
                    scores = [
                        s
                        for s in (
                            result.faithfulness_score,
                            result.answer_relevancy_score,
                            result.context_recall_score,
                        )
                        if s is not None
                    ]
                    result.overall_score = round(sum(scores) / len(scores), 3) if scores else None
            logger.info("ragas_scoring_complete", scored=len(successful))
        except Exception as exc:
            logger.error("ragas_scoring_failed", error=str(exc))

        return results

    def _run_ragas_sync(self, dataset: Dataset):
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        ragas_llm = LangchainLLMWrapper(self._get_ragas_llm())
        embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(model_name=settings.embedding_model)
        )
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_recall],
            llm=ragas_llm,
            embeddings=embeddings,
            raise_exceptions=False,
        )
        return result.to_pandas()

    def _build_report(
        self,
        results: list[QuestionResult],
        pipeline_start: float,
    ) -> dict:
        total_time = round(time.perf_counter() - pipeline_start, 2)
        successful = [r for r in results if r.success]

        category_stats: dict[str, dict[str, Any]] = {}
        for r in results:
            cat = r.category
            if cat not in category_stats:
                category_stats[cat] = {
                    "count": 0,
                    "faithfulness": [],
                    "answer_relevancy": [],
                    "context_recall": [],
                    "overall": [],
                    "avg_latency_ms": [],
                }
            category_stats[cat]["count"] += 1
            if r.success:
                category_stats[cat]["avg_latency_ms"].append(r.latency_ms)
                for metric in ("faithfulness", "answer_relevancy", "context_recall", "overall"):
                    val = getattr(r, f"{metric}_score", None)
                    if val is not None:
                        category_stats[cat][metric].append(val)

        for cat, stats in category_stats.items():
            for metric in ("faithfulness", "answer_relevancy", "context_recall", "overall"):
                vals = stats[metric]
                stats[metric] = round(sum(vals) / len(vals), 3) if vals else None
            lat_vals = stats["avg_latency_ms"]
            stats["avg_latency_ms"] = (
                round(sum(lat_vals) / len(lat_vals), 1) if lat_vals else None
            )

        def avg_metric(metric_name: str) -> Optional[float]:
            vals = [
                getattr(r, f"{metric_name}_score")
                for r in successful
                if getattr(r, f"{metric_name}_score") is not None
            ]
            return round(sum(vals) / len(vals), 3) if vals else None

        ordered_categories = list(dict.fromkeys(r.category for r in results))

        return {
            "benchmark_info": {
                "total_questions": len(results),
                "successful_questions": len(successful),
                "failed_questions": len(results) - len(successful),
                "categories": ordered_categories,
                "disclaimer": self.DOMAIN_DISCLAIMER,
            },
            "summary": {
                "successful_questions": len(successful),
                "total_time_seconds": total_time,
                "avg_latency_ms": (
                    round(sum(r.latency_ms for r in successful) / len(successful), 1)
                    if successful
                    else 0.0
                ),
                "overall_ragas_score": avg_metric("overall"),
                "faithfulness": avg_metric("faithfulness"),
                "answer_relevancy": avg_metric("answer_relevancy"),
                "context_recall": avg_metric("context_recall"),
            },
            "category_breakdown": category_stats,
            "questions": [r.to_dict() for r in results],
            "config": {
                "llm_model": settings.get_llm_model_name(),
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
            },
        }

    def _save_report(self, report: dict) -> None:
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info("report_saved", path=str(self._output_path))

    @staticmethod
    def _safe_float(val: Any) -> Optional[float]:
        try:
            if val is None:
                return None
            f = float(val)
            return round(f, 3) if not (f != f) else None
        except (TypeError, ValueError):
            return None


async def main() -> None:
    configure_logging()
    evaluator = RAGASEvaluator()
    await evaluator._orchestrator.ingest([
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://arxiv.org/pdf/1706.03762",
    ])
    await evaluator.run_benchmark(pace_seconds=2.5)


if __name__ == "__main__":
    asyncio.run(main())
