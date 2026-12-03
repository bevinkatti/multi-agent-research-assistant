"use client";

import { useRef, useState } from "react";
import {
  AlertTriangle,
  Database,
  Eye,
  EyeOff,
  FileUp,
  KeyRound,
  Link2,
  Loader2,
  Trash2,
} from "lucide-react";
import { IndexStats, IngestResponse, ingestDocuments } from "@/lib/api";

interface DocumentUploadProps {
  apiKey: string;
  onApiKeyChange: (val: string) => void;
  stats: IndexStats | null;
  onStatsUpdated: () => Promise<void>;
  onToast: (type: "success" | "error", title: string, message?: string) => void;
}

export function DocumentUpload({
  apiKey,
  onApiKeyChange,
  stats,
  onStatsUpdated,
  onToast,
}: DocumentUploadProps) {
  const [showKey, setShowKey] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [urlsInput, setUrlsInput] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [lastResult, setLastResult] = useState<IngestResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFilesSelected = (files: FileList | null) => {
    if (!files) return;
    const pdfs = Array.from(files).filter((f) =>
      f.name.toLowerCase().endsWith(".pdf")
    );
    if (pdfs.length !== files.length) {
      onToast("error", "Unsupported file skipped", "Only .pdf files are accepted.");
    }
    if (pdfs.length > 0) {
      setSelectedFiles((prev) => {
        const names = new Set(prev.map((p) => p.name));
        return [...prev, ...pdfs.filter((p) => !names.has(p.name))];
      });
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    handleFilesSelected(e.dataTransfer.files);
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    const urls = urlsInput
      .split(/\r?\n/)
      .map((u) => u.trim())
      .filter(Boolean);

    if (selectedFiles.length === 0 && urls.length === 0) {
      onToast("error", "Nothing to ingest", "Drop a PDF or enter a URL first.");
      return;
    }

    if (!apiKey.trim()) {
      onToast(
        "error",
        "Admin API Key required",
        "Enter RESEARCH_API_KEY in the Admin API Key field."
      );
      return;
    }

    setIsUploading(true);
    setProgressPct(10);

    try {
      const response = await ingestDocuments(
        selectedFiles,
        urls,
        apiKey.trim(),
        (pct) => setProgressPct(pct)
      );
      setProgressPct(100);
      setLastResult(response);
      setSelectedFiles([]);
      setUrlsInput("");
      await onStatsUpdated();

      onToast(
        "success",
        "Documents ingested",
        `Added ${response.total_chunks_added} new chunk(s) across ${response.successful_sources}/${response.total_sources} source(s).`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Ingestion failed";
      onToast("error", "Ingestion failed", msg);
    } finally {
      setIsUploading(false);
      setTimeout(() => setProgressPct(0), 600);
    }
  };

  return (
    <div className="space-y-6">
<<<<<<< HEAD
      <header className="space-y-1.5">
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          Document library
        </h1>
        <p className="text-sm text-[#A1A1AA]">
          Upload PDFs or scrape web articles into ChromaDB for ReaderAgent retrieval.
        </p>
      </header>

=======
>>>>>>> hf/main
      {stats?.is_ephemeral && (
        <div className="flex items-center gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#F59E0B]" />
          <span>Index resets on restart — uploads are session-only.</span>
        </div>
      )}

<<<<<<< HEAD
      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_330px]">
        {/* Left: Ingestion Card */}
        <form
          onSubmit={handleIngest}
          className="panel-surface space-y-5 rounded-2xl p-6"
        >
          <div className="flex items-center justify-between border-b border-white/[0.08] pb-3.5">
            <h2 className="text-sm font-medium text-white">
              Ingest PDFs & Web Articles
            </h2>
            <span className="font-mono text-[11px] text-[#71717A] tabular-nums">
=======
      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        {/* Left: Ingestion Card */}
        <form
          onSubmit={handleIngest}
          className="panel-surface space-y-5 rounded-xl p-6"
        >
          <div className="flex items-center justify-between border-b border-slate-400/[0.12] pb-3.5">
            <h2 className="font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
              Ingest PDFs & Web Articles
            </h2>
            <span className="font-mono text-[11px] text-[#64748B] tabular-nums">
>>>>>>> hf/main
              512-char chunks · 50 overlap
            </span>
          </div>

          <div>
<<<<<<< HEAD
            <label className="mb-1.5 flex items-center gap-1.5 text-xs text-[#A1A1AA]">
              <KeyRound className="h-3.5 w-3.5 text-[#A78BFA]" />
=======
            <label className="mb-1.5 flex items-center gap-1.5 font-mono text-[11px] text-[#94A3B8]">
              <KeyRound className="h-3 w-3 text-indigo-400" />
>>>>>>> hf/main
              Admin API Key (sessionStorage)
            </label>
            <div className="relative">
              <input
                type={showKey ? "text" : "password"}
                value={apiKey}
                onChange={(e) => onApiKeyChange(e.target.value)}
                placeholder="Enter RESEARCH_API_KEY to authorize uploads"
                autoComplete="off"
<<<<<<< HEAD
                className="w-full rounded-xl border border-white/[0.08] bg-[#1A1A20] py-2.5 pl-3.5 pr-10 font-mono text-xs text-white placeholder-[#71717A] transition-colors focus:border-white/25 focus:outline-none"
=======
                className="w-full rounded-lg border border-slate-400/[0.14] bg-[#161C2C] py-2 pl-3 pr-10 font-mono text-xs text-[#F1F5F9] placeholder-[#64748B] transition-all focus:border-indigo-500/50 focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
>>>>>>> hf/main
              />
              <button
                type="button"
                onClick={() => setShowKey((prev) => !prev)}
<<<<<<< HEAD
                className="absolute right-3 top-1/2 -translate-y-1/2 text-[#71717A] hover:text-white"
=======
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#64748B] hover:text-[#F1F5F9]"
>>>>>>> hf/main
                aria-label={showKey ? "Hide API key" : "Show API key"}
              >
                {showKey ? (
                  <EyeOff className="h-3.5 w-3.5" />
                ) : (
                  <Eye className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>

          <div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  fileInputRef.current?.click();
                }
              }}
<<<<<<< HEAD
              className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed px-4 py-8 text-center transition-colors ${
                isDragging
                  ? "border-violet-400/60 bg-violet-500/10"
                  : "border-white/[0.12] bg-[#0E0E12] hover:border-white/25 hover:bg-[#1A1A20]/50"
              }`}
            >
              <FileUp className="mb-2.5 h-6 w-6 text-[#A78BFA]" />
              <p className="text-xs font-medium text-white">
                Drag & drop PDF files here, or click to browse
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#71717A]">
=======
              className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-4 py-8 text-center transition-all ${
                isDragging
                  ? "border-indigo-400/60 bg-indigo-500/10"
                  : "border-slate-400/20 bg-[#0D111A] hover:border-indigo-400/40 hover:bg-[#161C2C]/60"
              }`}
            >
              <FileUp className="mb-2.5 h-6 w-6 text-indigo-400" />
              <p className="text-xs font-medium text-[#F1F5F9]">
                Drag & drop PDF files here, or click to browse
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#64748B]">
>>>>>>> hf/main
                Max 25 MB per file · embedded with all-MiniLM-L6-v2
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                multiple
                onChange={(e) => handleFilesSelected(e.target.files)}
                className="hidden"
              />
            </div>

            {selectedFiles.length > 0 && (
<<<<<<< HEAD
              <ul className="mt-3 divide-y divide-white/[0.06] rounded-xl border border-white/[0.08] bg-[#1A1A20]">
                {selectedFiles.map((file) => (
                  <li
                    key={file.name}
                    className="flex items-center justify-between px-3.5 py-2.5 font-mono text-[11px]"
                  >
                    <span className="truncate text-white">
                      {file.name}{" "}
                      <span className="text-[#71717A] tabular-nums">
=======
              <ul className="mt-3 divide-y divide-slate-400/[0.12] rounded-lg border border-slate-400/[0.14] bg-[#161C2C]">
                {selectedFiles.map((file) => (
                  <li
                    key={file.name}
                    className="flex items-center justify-between px-3.5 py-2 font-mono text-[11px]"
                  >
                    <span className="truncate text-[#F1F5F9]">
                      {file.name}{" "}
                      <span className="text-[#64748B] tabular-nums">
>>>>>>> hf/main
                        ({(file.size / 1024).toFixed(0)} KB)
                      </span>
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedFiles((prev) =>
                          prev.filter((f) => f.name !== file.name)
                        )
                      }
<<<<<<< HEAD
                      className="text-[#71717A] hover:text-rose-400"
=======
                      className="text-[#64748B] hover:text-rose-400"
>>>>>>> hf/main
                      aria-label={`Remove ${file.name}`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div>
<<<<<<< HEAD
            <label className="mb-1.5 flex items-center gap-1.5 text-xs text-[#A1A1AA]">
              <Link2 className="h-3.5 w-3.5 text-sky-300" />
=======
            <label className="mb-1.5 flex items-center gap-1.5 font-mono text-[11px] text-[#94A3B8]">
              <Link2 className="h-3 w-3 text-[#A78BFA]" />
>>>>>>> hf/main
              Article or PDF URLs (one per line)
            </label>
            <textarea
              rows={3}
              value={urlsInput}
              onChange={(e) => setUrlsInput(e.target.value)}
              placeholder={
                "https://arxiv.org/pdf/1706.03762\nhttps://lilianweng.github.io/posts/2023-06-23-agent/"
              }
<<<<<<< HEAD
              className="w-full rounded-xl border border-white/[0.08] bg-[#1A1A20] p-3 font-mono text-xs text-white placeholder-[#71717A] transition-colors focus:border-white/25 focus:outline-none"
=======
              className="w-full rounded-lg border border-slate-400/[0.14] bg-[#161C2C] p-3 font-mono text-xs text-[#F1F5F9] placeholder-[#64748B] transition-all focus:border-indigo-500/50 focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
>>>>>>> hf/main
            />
          </div>

          {isUploading && (
            <div className="space-y-1.5">
<<<<<<< HEAD
              <div className="flex justify-between font-mono text-[11px] text-[#A1A1AA] tabular-nums">
                <span>Indexing into ChromaDB...</span>
                <span>{progressPct}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1A1A20]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#38BDF8] to-[#34D399] transition-all duration-300"
=======
              <div className="flex justify-between font-mono text-[11px] text-[#94A3B8] tabular-nums">
                <span>Indexing into ChromaDB...</span>
                <span>{progressPct}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#161C2C]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#6366F1] to-[#10B981] transition-all duration-300"
>>>>>>> hf/main
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={isUploading}
<<<<<<< HEAD
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#F4F4F5] px-4 py-2 text-xs font-medium text-[#09090B] transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
=======
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-gradient-to-b from-[#6366F1] to-[#4F46E5] px-4 py-2 text-xs font-medium text-white shadow-sm transition-all hover:shadow-[0_4px_16px_rgba(99,102,241,0.3)] disabled:cursor-not-allowed disabled:opacity-50"
>>>>>>> hf/main
          >
            {isUploading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Ingesting...
              </>
            ) : (
<<<<<<< HEAD
              "Ingest documents"
=======
              "Ingest Documents"
>>>>>>> hf/main
            )}
          </button>

          {lastResult && (
<<<<<<< HEAD
            <div className="rounded-xl border border-white/[0.08] bg-[#0E0E12] p-3.5 font-mono text-xs">
              <p className="text-[#34D399] tabular-nums">
=======
            <div className="rounded-lg border border-slate-400/[0.12] bg-[#0D111A] p-3.5 font-mono text-xs">
              <p className="text-[#10B981] tabular-nums">
>>>>>>> hf/main
                Last ingest: +{lastResult.total_chunks_added} chunks (
                {lastResult.successful_sources}/{lastResult.total_sources}{" "}
                sources)
              </p>
              <div className="mt-2 space-y-1">
                {lastResult.details.map((d, i) => (
                  <p
                    key={`${d.source}-${i}`}
                    className={`truncate text-[11px] tabular-nums ${
<<<<<<< HEAD
                      d.success ? "text-[#A1A1AA]" : "text-rose-300"
=======
                      d.success ? "text-[#94A3B8]" : "text-rose-300"
>>>>>>> hf/main
                    }`}
                  >
                    {d.success ? "✓" : "✕"} {d.source} —{" "}
                    {d.success ? `${d.chunks_added} added` : d.error}
                  </p>
                ))}
              </div>
            </div>
          )}
        </form>

<<<<<<< HEAD
        {/* Right Panel: Index Status */}
        <aside className="panel-surface space-y-5 rounded-2xl p-5 xl:sticky xl:top-6">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-medium text-white">
              <Database className="h-4 w-4 text-[#A1A1AA]" />
              Index status
=======
        {/* Right Sticky Inspector: Index Status */}
        <aside className="panel-surface space-y-5 rounded-xl p-5 lg:sticky lg:top-20">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
              <Database className="h-3.5 w-3.5 text-[#A78BFA]" />
              Index Status
>>>>>>> hf/main
            </h2>
            {stats && (
              <span
                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${
                  stats.is_ephemeral
<<<<<<< HEAD
                    ? "border-amber-500/30 bg-amber-500/15 text-[#F59E0B]"
                    : "border-emerald-500/30 bg-emerald-500/15 text-[#34D399]"
=======
                    ? "border-amber-500/30 bg-amber-500/10 text-[#F59E0B]"
                    : "border-emerald-500/30 bg-emerald-500/10 text-[#10B981]"
>>>>>>> hf/main
                }`}
              >
                {stats.is_ephemeral ? "Ephemeral" : "Persistent"}
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2.5 tabular-nums">
<<<<<<< HEAD
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">Documents</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
                {stats?.document_count ?? 0}
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">Total chunks</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
=======
            <div className="rounded-lg border border-slate-400/[0.12] border-t-2 border-t-[#6366F1] bg-[#161C2C] px-3 py-2.5">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                Documents
              </p>
              <p className="mt-1 font-mono text-xl font-semibold text-[#F1F5F9]">
                {stats?.document_count ?? 0}
              </p>
            </div>
            <div className="rounded-lg border border-slate-400/[0.12] border-t-2 border-t-[#A78BFA] bg-[#161C2C] px-3 py-2.5">
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                Total Chunks
              </p>
              <p className="mt-1 font-mono text-xl font-semibold text-[#F1F5F9]">
>>>>>>> hf/main
                {stats?.chunk_count ?? 0}
              </p>
            </div>
          </div>

<<<<<<< HEAD
          <dl className="space-y-2.5 border-t border-white/[0.07] pt-4 font-mono text-xs">
            <div className="flex items-center justify-between gap-3">
              <dt className="text-[#71717A]">Storage mode</dt>
              <dd className="text-[#F4F4F5]">
=======
          <dl className="space-y-2.5 border-t border-slate-400/[0.1] pt-4 font-mono text-xs">
            <div className="flex items-center justify-between gap-3">
              <dt className="text-[#64748B]">Storage Mode</dt>
              <dd className="text-[#F1F5F9]">
>>>>>>> hf/main
                {stats
                  ? stats.is_ephemeral
                    ? "Ephemeral (/tmp)"
                    : "ChromaDB Disk"
                  : "—"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
<<<<<<< HEAD
              <dt className="shrink-0 text-[#71717A]">Path</dt>
              <dd className="truncate text-[#A1A1AA]">
=======
              <dt className="shrink-0 text-[#64748B]">Path</dt>
              <dd className="truncate text-[#94A3B8]">
>>>>>>> hf/main
                {stats?.storage_path || "—"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
<<<<<<< HEAD
              <dt className="shrink-0 text-[#71717A]">Last updated</dt>
              <dd className="truncate text-[#A1A1AA] tabular-nums">
=======
              <dt className="shrink-0 text-[#64748B]">Last Updated</dt>
              <dd className="truncate text-[#94A3B8] tabular-nums">
>>>>>>> hf/main
                {stats?.last_updated
                  ? new Date(stats.last_updated).toLocaleString()
                  : "Never"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
<<<<<<< HEAD
              <dt className="shrink-0 text-[#71717A]">Embeddings</dt>
              <dd className="text-[#A1A1AA] tabular-nums">
=======
              <dt className="shrink-0 text-[#64748B]">Embeddings</dt>
              <dd className="text-[#94A3B8] tabular-nums">
>>>>>>> hf/main
                {stats?.embedding_model || "all-MiniLM-L6-v2"} (
                {stats?.embedding_dim ?? 384}d)
              </dd>
            </div>
          </dl>
        </aside>
      </div>
    </div>
  );
}
