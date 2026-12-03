"use client";

<<<<<<< HEAD
import { Sparkles } from "lucide-react";
=======
>>>>>>> hf/main
import { CriticScoreEvent } from "@/lib/api";

interface CriticScorecardProps {
  scorecard: CriticScoreEvent | null;
}

const DIMENSION_LABELS: Array<{ key: string; label: string }> = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "relevance", label: "Relevance" },
  { key: "groundedness", label: "Groundedness" },
  { key: "consistency", label: "Consistency" },
<<<<<<< HEAD
  { key: "hallucination_safety", label: "Hallucination safety" },
=======
  { key: "hallucination_safety", label: "Hallucination Safety" },
>>>>>>> hf/main
];

export function CriticScorecard({ scorecard }: CriticScorecardProps) {
  return (
<<<<<<< HEAD
    <section className="panel-surface rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-medium text-[#F4F4F5]">
          <Sparkles className="h-4 w-4 text-[#A1A1AA]" />
          <span>Evaluation (Critic)</span>
        </h2>

        {scorecard ? (
          <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
            <span className="text-sm font-semibold text-white">
=======
    <section className="panel-surface rounded-xl p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
          Critic Scorecard
        </h2>
        {scorecard ? (
          <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
            <span className="font-semibold text-[#F1F5F9]">
>>>>>>> hf/main
              {scorecard.final_score.toFixed(2)}
            </span>
            <span
              className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
                scorecard.passed
<<<<<<< HEAD
                  ? "border-emerald-500/30 bg-emerald-500/15 text-[#34D399]"
                  : "border-amber-500/30 bg-amber-500/15 text-[#F59E0B]"
=======
                  ? "border-emerald-500/30 bg-emerald-500/10 text-[#10B981]"
                  : "border-amber-500/30 bg-amber-500/10 text-[#F59E0B]"
>>>>>>> hf/main
              }`}
            >
              {scorecard.passed ? "PASS" : "RETRY"}
            </span>
          </div>
        ) : (
<<<<<<< HEAD
          <span className="font-mono text-xs text-[#71717A]">—</span>
=======
          <span className="font-mono text-[11px] text-[#64748B]">—</span>
>>>>>>> hf/main
        )}
      </div>

      {!scorecard ? (
<<<<<<< HEAD
        <p className="text-xs leading-relaxed text-[#71717A]">
=======
        <p className="font-mono text-[11px] leading-relaxed text-[#64748B]">
>>>>>>> hf/main
          Awaiting CriticAgent 5-dimension evaluation and source cross-check.
        </p>
      ) : (
        <>
<<<<<<< HEAD
          <div className="mb-4 grid grid-cols-2 gap-2.5 tabular-nums">
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">LLM score</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
                {scorecard.llm_score.toFixed(2)}
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">Verified</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
=======
          {/* Elevated LLM vs Verified KPI tiles with subtle top accent lines */}
          <div className="mb-4 grid grid-cols-2 gap-2.5 tabular-nums">
            <div className="rounded-lg border border-slate-400/[0.12] border-t-2 border-t-[#6366F1] bg-[#161C2C] px-3 py-2.5">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                LLM Score
              </p>
              <p className="mt-1 font-mono text-lg font-semibold text-[#F1F5F9]">
                {scorecard.llm_score.toFixed(2)}
              </p>
            </div>
            <div className="rounded-lg border border-slate-400/[0.12] border-t-2 border-t-[#10B981] bg-[#161C2C] px-3 py-2.5">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                Verified
              </p>
              <p className="mt-1 font-mono text-lg font-semibold text-[#F1F5F9]">
>>>>>>> hf/main
                {scorecard.verified_score.toFixed(2)}
              </p>
            </div>
          </div>

          <div className="space-y-3">
            {DIMENSION_LABELS.map(({ key, label }) => {
              const dim = scorecard.dimensions?.[key];
              const val = dim?.score ?? 0;
              const pct = Math.max(0, Math.min(100, Math.round(val * 100)));

              return (
                <div key={key} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
<<<<<<< HEAD
                    <span className="text-[#D4D4D8]">{label}</span>
                    <span className="font-mono text-[11px] font-medium text-[#E4E4E7] tabular-nums">
                      {val.toFixed(2)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1A1A20]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#38BDF8] to-[#34D399] transition-all duration-500"
=======
                    <span className="text-[#94A3B8]">{label}</span>
                    <span className="font-mono text-[11px] font-medium text-[#F1F5F9] tabular-nums">
                      {val.toFixed(2)}
                    </span>
                  </div>
                  <div className="h-1 w-full overflow-hidden rounded-full bg-[#161C2C]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#6366F1] to-[#10B981] transition-all duration-500"
>>>>>>> hf/main
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

<<<<<<< HEAD
          <p className="mt-4 border-t border-white/[0.07] pt-3 text-[11px] leading-relaxed text-[#71717A]">
=======
          <p className="mt-4 border-t border-slate-400/[0.1] pt-3 text-[11px] leading-relaxed text-[#64748B]">
>>>>>>> hf/main
            LLM scores are self-assessed; Verified scores use source
            cross-checking.
          </p>
        </>
      )}
    </section>
  );
}
