#!/usr/bin/env python3
"""
Offline CLI runner for the 30-question RAGAS benchmark.
Saves results to eval/benchmark_results.json (served by GET /api/evaluate/latest).

Usage:
    python eval/run_benchmark.py --mode full
    python eval/run_benchmark.py --mode quick --skip-ingest
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure repo root is on sys.path when executed as `python eval/run_benchmark.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import settings
from evaluation.ragas_eval import RAGASEvaluator, get_benchmark_questions
from logger import configure_logging


async def run_cli(mode: str, skip_ingest: bool, skip_ragas: bool, pace: float) -> None:
    configure_logging(settings.log_level)
    questions = get_benchmark_questions(mode)

    print("=" * 64)
    print("Multi-Agent Research Assistant — Offline RAGAS Benchmark")
    print(f"Mode: {mode} | Questions: {len(questions)} | Pace: {pace}s")
    print("=" * 64)

    evaluator = RAGASEvaluator(output_path="eval/benchmark_results.json")

    if not skip_ingest:
        print("\nIngesting reference AI/ML corpus into ChromaDB...")
        await evaluator._orchestrator.ingest([
            "https://lilianweng.github.io/posts/2023-06-23-agent/",
            "https://arxiv.org/pdf/1706.03762",
        ])

    print("\nRunning benchmark...")
    report = await evaluator.run_benchmark(
        questions=questions,
        max_concurrent=1,
        skip_ragas=skip_ragas,
        pace_seconds=pace,
        save_report=True,
    )

    summary = report["summary"]
    print("\n" + "=" * 64)
    print("BENCHMARK SUMMARY")
    print("=" * 64)
    print(f"Completed:        {summary['successful_questions']}/{len(questions)}")
    print(f"Faithfulness:     {summary.get('faithfulness')}")
    print(f"Answer Relevancy: {summary.get('answer_relevancy')}")
    print(f"Context Recall:   {summary.get('context_recall')}")
    print(f"Overall RAGAS:    {summary.get('overall_ragas_score')}")
    print(f"Saved report:     eval/benchmark_results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline RAGAS benchmark.")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument(
        "--pace",
        type=float,
        default=2.5,
        help="Seconds to pause between questions to respect Groq free-tier RPM limits",
    )
    args = parser.parse_args()
    asyncio.run(run_cli(args.mode, args.skip_ingest, args.skip_ragas, args.pace))


if __name__ == "__main__":
    main()
