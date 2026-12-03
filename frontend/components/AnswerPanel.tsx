"use client";

import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

interface AnswerPanelProps {
  answer: string;
  isStreaming: boolean;
  onCitationClick?: (citationNumber: number) => void;
}

/**
 * Normalize LaTeX delimiters (\(...\), \[...\], and standalone LaTeX [...] blocks)
 * plus citation markers (【1†L1-L4】 / [1]) outside fenced and inline code blocks.
 */
export function normalizeMathAndCitations(markdown: string): string {
  if (!markdown) return "";

  const segments = markdown.split(/(```[\s\S]*?```|`[^`\n]+`)/g);
  return segments
    .map((segment, index) => {
      if (index % 2 === 1) return segment;

      let out = segment.replace(
        /\\\[([\s\S]*?)\\\]/g,
        (_m, expr: string) => `\n$$\n${expr.trim()}\n$$\n`
      );

      out = out.replace(
        /\\\(([\s\S]*?)\\\)/g,
        (_m, expr: string) => `$${expr.trim()}$`
      );

      out = out.replace(
        /^[ \t]*\[[ \t]*([^\n\]]*(?:\\[a-zA-Z]+|[_^])[^\n\]]*)[ \t]*\][ \t]*$/gm,
        (_m, expr: string) => `\n$$\n${expr.trim()}\n$$\n`
      );

      out = out.replace(/【([^】]+)】/g, (_full, inner: string) => {
        const nums = inner.match(/\d+/g);
        if (!nums || nums.length === 0) return "";
        return nums.map((n) => `[${n}](#cite-${n})`).join("");
      });

      out = out.replace(
        /\[(\d{1,2}(?:\s*,\s*\d{1,2})+)\](?!\(|:)/g,
        (_full, group: string) =>
          group
            .split(",")
            .map((n) => n.trim())
            .filter(Boolean)
            .map((n) => `[${n}](#cite-${n})`)
            .join("")
      );

      out = out.replace(
        /(?<!\\)\[(\d{1,2})\](?!\(|:)/g,
        "[$1](#cite-$1)"
      );

      return out;
    })
    .join("");
}

export function AnswerPanel({
  answer,
  isStreaming,
  onCitationClick,
}: AnswerPanelProps) {
  const formattedAnswer = normalizeMathAndCitations(answer);

  if (!answer && isStreaming) {
    return (
      <div className="space-y-3 py-4" aria-label="Generating answer">
        <div className="h-5 w-48 animate-pulse rounded-md bg-white/[0.06]" />
        <div className="h-3.5 w-full animate-pulse rounded bg-white/[0.05]" />
        <div className="h-3.5 w-11/12 animate-pulse rounded bg-white/[0.05]" />
        <div className="h-3.5 w-4/5 animate-pulse rounded bg-white/[0.05]" />
      </div>
    );
  }

  if (!answer) {
    return (
      <div className="py-12 text-center">
        <p className="text-sm text-[#A1A1AA]">
          Enter a question above to run SearchAgent, ReaderAgent, CriticAgent, and Synthesizer.
        </p>
        <p className="mt-1.5 text-xs text-[#71717A]">
          Answers stream token-by-token after dual LLM + source cross-check verification.
        </p>
      </div>
    );
  }

  return (
    <article className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          a: ({ href, children, ...props }) => {
            if (href && href.startsWith("#cite-")) {
              const citeNum = Number.parseInt(href.slice(6), 10);
              return (
                <button
                  type="button"
                  onClick={() => onCitationClick?.(Number.isNaN(citeNum) ? 1 : citeNum)}
                  title="Inspect source"
                  className="mx-0.5 inline-flex h-5 min-w-[20px] items-center justify-center rounded border border-white/[0.12] bg-[#1E1E26] px-1.5 font-mono text-[10px] font-medium text-[#E4E4E7] transition-colors hover:border-white/30 hover:bg-[#272730] tabular-nums align-baseline"
                >
                  {children}
                </button>
              );
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                {...props}
              >
                {children}
              </a>
            );
          },
        }}
      >
        {formattedAnswer}
      </ReactMarkdown>
      {isStreaming && (
        <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-[#A78BFA] align-middle" />
      )}
    </article>
  );
}
