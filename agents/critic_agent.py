# ============================================================
# agents/critic_agent.py
#
# Critic Agent combining:
# 1. 5-dimension LLM JSON judge (faithfulness, relevance,
#    groundedness, consistency, hallucination_safety)
# 2. Concurrent deterministic heuristic cross-check against raw
#    retrieved Tavily snippets and ChromaDB chunks (via asyncio.gather)
# 3. Blended final score: 0.6 * llm_score + 0.4 * verified_score
# ============================================================

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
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

logger = get_logger(__name__)

# Common English stopwords excluded when extracting noun phrases / key terms
_STOPWORDS = {
    "about", "above", "after", "again", "against", "all", "also", "although",
    "among", "an", "and", "another", "any", "are", "around", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "down",
    "during", "each", "either", "enough", "even", "every", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "however", "if", "in", "into",
    "is", "it", "its", "itself", "just", "least", "less", "like", "made",
    "make", "many", "may", "might", "more", "most", "much", "must", "neither",
    "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "out", "over", "own", "per", "provide", "provided",
    "provides", "rather", "referenced", "same", "several", "she", "should",
    "since", "so", "some", "sources", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "though", "through", "thus", "to", "too", "under", "until",
    "up", "upon", "use", "used", "using", "very", "was", "we", "were",
    "what", "when", "where", "whether", "which", "while", "who", "whom",
    "whose", "why", "will", "with", "within", "without", "would", "you",
    "your", "yours", "answer", "summary", "question", "results", "document",
    "documents", "excerpts", "chunk", "chunks", "search", "web",
}


# ── Deterministic Heuristic Verification ───────────────────────────────────────

@dataclass
class HeuristicVerification:
    """Result of deterministic source cross-checking (zero LLM calls)."""
    faithfulness_score: float
    hallucination_safety_score: float
    verified_score: float
    matched_terms: int
    total_terms: int
    verified_numbers: int
    total_numbers: int
    unverified_numbers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "faithfulness": round(self.faithfulness_score, 3),
            "hallucination_safety": round(self.hallucination_safety_score, 3),
            "verified_score": round(self.verified_score, 3),
            "matched_terms": self.matched_terms,
            "total_terms": self.total_terms,
            "verified_numbers": self.verified_numbers,
            "total_numbers": self.total_numbers,
            "unverified_numbers": self.unverified_numbers,
        }


def _strip_boilerplate_and_citations(text: str) -> str:
    """Remove trailing Sources/Referenced chunks sections, URLs, and citation tags."""
    if not text:
        return ""
    cleaned = re.split(r"(?im)^\s*(?:sources|referenced chunks)\s*:", text, maxsplit=1)[0]
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"\[(?:Doc\s*)?\d+\]", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?m)^\s*\d+[\.\)]\s+", " ", cleaned)
    return cleaned.strip()


def _normalize_for_overlap(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9%.\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_key_terms_and_phrases(claim_text: str) -> list[str]:
    """
    Extract normalized candidate noun phrases and key content terms
    from synthesized agent claims without an LLM call.
    """
    cleaned = _strip_boilerplate_and_citations(claim_text)
    if not cleaned:
        return []

    candidates: list[str] = []
    seen: set[str] = set()

    # 1. Multi-word capitalized noun phrases (e.g., "Flash Attention", "Self Attention")
    for match in re.finditer(
        r"\b([A-Z][a-zA-Z0-9\-]*(?:\s+[A-Z][a-zA-Z0-9\-]*){1,3})\b",
        cleaned,
    ):
        phrase = _normalize_for_overlap(match.group(1))
        if phrase and phrase not in seen:
            seen.add(phrase)
            candidates.append(phrase)

    # 2. Significant content tokens / hyphenated technical terms
    norm = _normalize_for_overlap(cleaned)
    for token in norm.split():
        token_clean = token.strip(".-")
        if len(token_clean) < 4:
            continue
        if token_clean in _STOPWORDS:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?%?", token_clean):
            continue
        if token_clean not in seen:
            seen.add(token_clean)
            candidates.append(token_clean)

    return candidates


def extract_numeric_claims(claim_text: str) -> list[str]:
    """
    Extract numeric claims (years, percentages, counts, decimals) via regex,
    excluding version suffixes attached to letters (e.g., L6-v2).
    """
    cleaned = _strip_boilerplate_and_citations(claim_text)
    if not cleaned:
        return []
    pattern = r"(?<![A-Za-z0-9_.])\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_.])"
    seen: set[str] = set()
    nums: list[str] = []
    for match in re.finditer(pattern, cleaned):
        val = match.group(0)
        if val not in seen:
            seen.add(val)
            nums.append(val)
    return nums


def compute_heuristic_verification(
    claim_text: str,
    raw_snippets: list[str],
) -> HeuristicVerification:
    """
    Deterministic cross-check of agent claims against raw retrieved snippets/chunks.
    No LLM calls.
    """
    cleaned_claim = _strip_boilerplate_and_citations(claim_text)
    raw_corpus = "\n".join(s for s in raw_snippets if s and s.strip())
    norm_corpus = _normalize_for_overlap(raw_corpus)
    corpus_tokens = set(norm_corpus.split()) if norm_corpus else set()

    terms = extract_key_terms_and_phrases(cleaned_claim)
    numbers = extract_numeric_claims(cleaned_claim)

    if not cleaned_claim or not raw_corpus.strip():
        return HeuristicVerification(
            faithfulness_score=0.0,
            hallucination_safety_score=0.0,
            verified_score=0.0,
            matched_terms=0,
            total_terms=len(terms),
            verified_numbers=0,
            total_numbers=len(numbers),
            unverified_numbers=numbers,
        )

    # 1. Faithfulness heuristic: normalized phrase/token overlap
    matched_term_score = 0.0
    matched_count = 0
    for term in terms:
        if " " in term:
            if term in norm_corpus:
                matched_term_score += 1.0
                matched_count += 1
            else:
                sub_tokens = [t for t in term.split() if t not in _STOPWORDS]
                if sub_tokens and all(
                    (st in corpus_tokens or st in norm_corpus) for st in sub_tokens
                ):
                    matched_term_score += 0.75
                    matched_count += 1
        else:
            if term in corpus_tokens or term in norm_corpus:
                matched_term_score += 1.0
                matched_count += 1
            elif len(term) >= 6 and any(
                ct.startswith(term[:5]) or term.startswith(ct[:5])
                for ct in corpus_tokens
                if len(ct) >= 5
            ):
                matched_term_score += 0.8
                matched_count += 1

    faithfulness = (
        min(1.0, matched_term_score / len(terms)) if terms else 0.0
    )

    # 2. Hallucination safety heuristic: verbatim numeric claim check
    raw_compact = raw_corpus.replace(",", "")
    verified_nums = 0
    unverified: list[str] = []
    for num in numbers:
        num_compact = num.replace(",", "")
        if num in raw_corpus or num_compact in raw_compact:
            verified_nums += 1
        else:
            unverified.append(num)

    if numbers:
        hallucination_safety = verified_nums / len(numbers)
    else:
        # No numeric claims made: safe if text is at least partially grounded in sources
        hallucination_safety = 1.0 if faithfulness >= 0.25 else round(0.4 + 0.6 * faithfulness, 3)

    verified_score = round(0.6 * faithfulness + 0.4 * hallucination_safety, 3)

    return HeuristicVerification(
        faithfulness_score=round(faithfulness, 3),
        hallucination_safety_score=round(hallucination_safety, 3),
        verified_score=verified_score,
        matched_terms=matched_count,
        total_terms=len(terms),
        verified_numbers=verified_nums,
        total_numbers=len(numbers),
        unverified_numbers=unverified,
    )


# ── Scorecard Schema ───────────────────────────────────────────────────────────

@dataclass
class DimensionScore:
    """Score for a single evaluation dimension."""
    score: float
    explanation: str
    passed: bool

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "explanation": self.explanation,
            "passed": self.passed,
        }


@dataclass
class CriticScorecard:
    """
    Complete scorecard returned by CriticAgent with separate
    LLM Score, Verified Score (deterministic cross-check), and Final Score.
    """
    query: str
    faithfulness: DimensionScore
    relevance: DimensionScore
    groundedness: DimensionScore
    consistency: DimensionScore
    hallucination_safety: DimensionScore
    llm_score: float
    verified_score: float
    final_score: float
    overall_score: float
    passed: bool
    recommendation: str      # "pass" | "retry" | "escalate"
    summary: str
    heuristic_details: dict = field(default_factory=dict)

    PASS_THRESHOLD: float = 0.6
    RETRY_THRESHOLD: float = 0.4

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "llm_score": round(self.llm_score, 3),
            "verified_score": round(self.verified_score, 3),
            "final_score": round(self.final_score, 3),
            "overall_score": round(self.overall_score, 3),
            "passed": self.passed,
            "recommendation": self.recommendation,
            "summary": self.summary,
            "dimensions": {
                "faithfulness": self.faithfulness.to_dict(),
                "relevance": self.relevance.to_dict(),
                "groundedness": self.groundedness.to_dict(),
                "consistency": self.consistency.to_dict(),
                "hallucination_safety": self.hallucination_safety.to_dict(),
            },
            "heuristic_details": self.heuristic_details,
        }

    def to_compact_dict(self) -> dict:
        """Minimal dict for Synthesizer prompt (PERF 2: minified JSON, no prose)."""
        return {
            "llm": round(self.llm_score, 2),
            "verified": round(self.verified_score, 2),
            "final": round(self.final_score, 2),
            "rec": self.recommendation,
            "dims": {
                "f": round(self.faithfulness.score, 2),
                "r": round(self.relevance.score, 2),
                "g": round(self.groundedness.score, 2),
                "c": round(self.consistency.score, 2),
                "h": round(self.hallucination_safety.score, 2),
            },
        }

    def to_sse_payload(self) -> dict:
        """Exact payload shape for SSE `event: critic_score`."""
        return {
            "llm_score": round(self.llm_score, 3),
            "verified_score": round(self.verified_score, 3),
            "final_score": round(self.final_score, 3),
            "dimensions": {
                "faithfulness": self.faithfulness.to_dict(),
                "relevance": self.relevance.to_dict(),
                "groundedness": self.groundedness.to_dict(),
                "consistency": self.consistency.to_dict(),
                "hallucination_safety": self.hallucination_safety.to_dict(),
            },
            "passed": self.passed,
        }

    def to_formatted_report(self) -> str:
        return json.dumps(self.to_compact_dict(), separators=(",", ":"))


# ── Critic Agent ───────────────────────────────────────────────────────────────

class CriticAgent:
    """
    Runs 5-dimension Groq JSON scoring and deterministic heuristic source
    cross-checking concurrently via asyncio.gather().
    """

    WEIGHTS = {
        "faithfulness": 0.30,
        "relevance": 0.25,
        "groundedness": 0.20,
        "consistency": 0.15,
        "hallucination_safety": 0.10,
    }

    SYSTEM_PROMPT = """Evaluate the combined research outputs across 5 dimensions (0.0-1.0).
Return ONE flat JSON object with these EXACT top-level keys (do NOT nest under search_agent/reader_agent, no markdown):
{
  "faithfulness": {"score": 0.0, "explanation": "one sentence"},
  "relevance": {"score": 0.0, "explanation": "one sentence"},
  "groundedness": {"score": 0.0, "explanation": "one sentence"},
  "consistency": {"score": 0.0, "explanation": "one sentence"},
  "hallucination_safety": {"score": 0.0, "explanation": "one sentence"},
  "summary": "1-2 sentence overall critique"
}
Rubric:
- faithfulness: Are claims supported by citations/evidence?
- relevance: Does the combined output directly answer the query?
- groundedness: Are facts specific and concrete?
- consistency: Do available sources agree? (If ReaderAgent has no local documents indexed, score based on SearchAgent consistency without penalizing empty index.)
- hallucination_safety: 1.0 = no fabricated claims."""

    def __init__(self, llm: Optional[Any] = None):
        self._llm = llm or get_llm(temperature=0.0, max_tokens=1024)
        logger.info(
            "critic_agent_initialized",
            provider=settings.default_llm_provider,
            model=settings.get_llm_model_name(),
        )

    async def run(self, state: ResearchState) -> ResearchState:
        query = state.get("query", "")
        search_result: Optional[AgentResult] = state.get("search_result")
        reader_result: Optional[AgentResult] = state.get("reader_result")

        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self._execute(query, search_result, reader_result),
                timeout=settings.agent_timeout_seconds,
            )
        except asyncio.TimeoutError:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error("critic_agent_timeout", query=query)
            result = AgentResult(
                agent_name="CriticAgent",
                status=AgentStatus.TIMEOUT,
                output="Critique timed out.",
                latency_ms=latency_ms,
                error=f"Timed out after {settings.agent_timeout_seconds}s",
            )

        current_errors = list(state.get("errors", []))
        if result.error:
            current_errors.append(f"CriticAgent: {result.error}")

        return {**state, "critic_result": result, "errors": current_errors}

    async def _execute(
        self,
        query: str,
        search_result: Optional[AgentResult],
        reader_result: Optional[AgentResult],
    ) -> AgentResult:
        start = time.perf_counter()
        with AgentCallLogger(logger, "CriticAgent", query) as call_log:
            try:
                # Run LLM judge and heuristic verification concurrently (PERF 4)
                llm_data, heuristic = await asyncio.gather(
                    self._score_llm(query, search_result, reader_result),
                    asyncio.to_thread(
                        self._run_heuristic_check,
                        search_result,
                        reader_result,
                    ),
                )

                scorecard = self._build_scorecard(query, llm_data, heuristic)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                call_log.set_output(
                    f"llm={scorecard.llm_score:.2f} verified={scorecard.verified_score:.2f} "
                    f"final={scorecard.final_score:.2f} rec={scorecard.recommendation}"
                )

                logger.info(
                    "critic_scored",
                    llm_score=scorecard.llm_score,
                    verified_score=scorecard.verified_score,
                    final_score=scorecard.final_score,
                    recommendation=scorecard.recommendation,
                )

                return AgentResult(
                    agent_name="CriticAgent",
                    status=AgentStatus.SUCCESS,
                    output=scorecard.to_formatted_report(),
                    raw_data=scorecard,
                    latency_ms=latency_ms,
                    metadata=scorecard.to_dict(),
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.error("critic_execution_failed", error=str(exc))
                return AgentResult(
                    agent_name="CriticAgent",
                    status=AgentStatus.FAILED,
                    output="Critique failed.",
                    latency_ms=latency_ms,
                    error=str(exc),
                )

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=settings.retry_base_delay, min=1, max=8),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    async def _score_llm(
        self,
        query: str,
        search_result: Optional[AgentResult],
        reader_result: Optional[AgentResult],
    ) -> dict:
        # PERF 2: Cap each agent summary passed to LLM judge at 500 chars
        search_text = (
            search_result.output[:500]
            if search_result and search_result.output
            else "No search result available."
        )
        reader_text = (
            reader_result.output[:500]
            if reader_result and reader_result.output
            else "No document result available."
        )

        user_prompt = (
            f"Query: {query}\n\n"
            f"Search Agent Answer:\n{search_text}\n\n"
            f"Reader Agent Answer:\n{reader_text}\n\n"
            "Return ONLY valid JSON."
        )
        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        response = await self._llm.ainvoke(messages)
        return self._parse_json(response.content.strip())

    def _run_heuristic_check(
        self,
        search_result: Optional[AgentResult],
        reader_result: Optional[AgentResult],
    ) -> HeuristicVerification:
        """Collect raw retrieved snippets/chunks and run deterministic cross-check."""
        raw_snippets: list[str] = []
        claims: list[str] = []

        if search_result and search_result.status == AgentStatus.SUCCESS:
            if search_result.output:
                claims.append(search_result.output)
            raw_search = search_result.raw_data
            if raw_search and getattr(raw_search, "results", None):
                for item in raw_search.results:
                    snippet = f"{getattr(item, 'title', '')} {getattr(item, 'content', '')}".strip()
                    if snippet:
                        raw_snippets.append(snippet)
                if getattr(raw_search, "answer", None):
                    raw_snippets.append(str(raw_search.answer))

        if reader_result and reader_result.status == AgentStatus.SUCCESS:
            meta = reader_result.metadata or {}
            has_chunks = meta.get("chunks_retrieved", 0) > 0
            if reader_result.output and has_chunks:
                claims.append(reader_result.output)
            raw_reader = reader_result.raw_data
            if raw_reader and getattr(raw_reader, "results", None):
                for item in raw_reader.results:
                    text = getattr(item, "text", "")
                    if text:
                        raw_snippets.append(text)

        return compute_heuristic_verification(
            claim_text="\n".join(claims),
            raw_snippets=raw_snippets,
        )

    def _parse_json(self, raw_text: str) -> dict:
        cleaned = re.sub(r"```(?:json)?", "", raw_text).strip().rstrip("`").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError(f"Could not parse critic JSON response: {cleaned[:200]}")

    def _build_scorecard(
        self,
        query: str,
        data: dict,
        heuristic: HeuristicVerification,
    ) -> CriticScorecard:
        # Unwrap if an LLM nested scores under "scores", "dimensions", or "search_agent"
        resolved = data
        if "faithfulness" not in resolved:
            for container_key in ("scores", "dimensions", "overall", "combined"):
                candidate = resolved.get(container_key)
                if isinstance(candidate, dict) and "faithfulness" in candidate:
                    resolved = candidate
                    break
            else:
                sa = resolved.get("search_agent")
                if isinstance(sa, dict) and "faithfulness" in sa:
                    resolved = sa

        def make_dimension(key: str, threshold: float = 0.5) -> DimensionScore:
            dim = resolved.get(key, {})
            if isinstance(dim, (int, float)):
                score = max(0.0, min(1.0, float(dim)))
                explanation = "Scored directly by LLM critic."
            elif isinstance(dim, dict):
                raw_score = float(dim.get("score", 0.5))
                score = max(0.0, min(1.0, raw_score))
                explanation = str(dim.get("explanation", "No explanation provided."))
            else:
                score = 0.5
                explanation = "No explanation provided."
            return DimensionScore(
                score=score,
                explanation=explanation,
                passed=score >= threshold,
            )

        faithfulness = make_dimension("faithfulness", threshold=0.5)
        relevance = make_dimension("relevance", threshold=0.6)
        groundedness = make_dimension("groundedness", threshold=0.5)
        consistency = make_dimension("consistency", threshold=0.4)
        hallucination_safety = make_dimension("hallucination_safety", threshold=0.5)

        llm_score = round(
            faithfulness.score * self.WEIGHTS["faithfulness"]
            + relevance.score * self.WEIGHTS["relevance"]
            + groundedness.score * self.WEIGHTS["groundedness"]
            + consistency.score * self.WEIGHTS["consistency"]
            + hallucination_safety.score * self.WEIGHTS["hallucination_safety"],
            3,
        )

        verified_score = heuristic.verified_score
        # FIX 2: Final score = 0.6 * llm_score + 0.4 * heuristic_score
        final_score = round(0.6 * llm_score + 0.4 * verified_score, 3)
        passed = final_score >= CriticScorecard.PASS_THRESHOLD

        if passed:
            recommendation = "pass"
        elif final_score >= CriticScorecard.RETRY_THRESHOLD:
            recommendation = "retry"
        else:
            recommendation = "escalate"

        return CriticScorecard(
            query=query,
            faithfulness=faithfulness,
            relevance=relevance,
            groundedness=groundedness,
            consistency=consistency,
            hallucination_safety=hallucination_safety,
            llm_score=llm_score,
            verified_score=verified_score,
            final_score=final_score,
            overall_score=final_score,
            passed=passed,
            recommendation=recommendation,
            summary=str(data.get("summary", "No summary provided.")),
            heuristic_details=heuristic.to_dict(),
        )

    async def critique(
        self,
        query: str,
        search_output: str,
        reader_output: str,
        raw_snippets: Optional[list[str]] = None,
    ) -> CriticScorecard:
        """Direct scoring helper for testing."""
        from tools.web_search import SearchResponse, SearchResult

        raw_data = None
        if raw_snippets:
            raw_data = SearchResponse(
                query=query,
                results=[
                    SearchResult(title="Snippet", url="", content=s, score=1.0)
                    for s in raw_snippets
                ],
                success=True,
            )

        search_result = AgentResult(
            agent_name="SearchAgent",
            status=AgentStatus.SUCCESS,
            output=search_output,
            raw_data=raw_data,
        )
        reader_result = AgentResult(
            agent_name="ReaderAgent",
            status=AgentStatus.SUCCESS,
            output=reader_output,
            metadata={"chunks_retrieved": 1 if reader_output else 0},
        )
        result = await self._execute(query, search_result, reader_result)
        if result.raw_data:
            return result.raw_data
        raise ValueError(f"Critique failed: {result.error}")
