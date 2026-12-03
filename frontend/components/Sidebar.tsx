"use client";

import { useState } from "react";
import {
  ArrowRight,
  ChevronRight,
  Eye,
  EyeOff,
  FileText,
  FlaskConical,
  FolderOpen,
  History,
  Home,
  KeyRound,
  Plus,
  Search,
  X,
} from "lucide-react";
import { HexagonLogo } from "@/components/HexagonLogo";
import { IndexStats } from "@/lib/api";
import { NavSection, RecentResearchSession } from "@/lib/researchTypes";

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  onNewResearch: () => void;
  recentSessions: RecentResearchSession[];
  activeSessionId: string | null;
  onSelectSession: (session: RecentResearchSession) => void;
  stats: IndexStats | null;
  adminApiKey: string;
  onAdminKeyChange: (val: string) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  label: string;
  Icon: typeof Home;
}> = [
  { id: "home", label: "Home", Icon: Home },
  { id: "research", label: "Research", Icon: Search },
  { id: "evaluations", label: "Evaluations", Icon: FlaskConical },
  { id: "documents", label: "Document library", Icon: FolderOpen },
];

export function Sidebar({
  activeSection,
  onSelectSection,
  onNewResearch,
  recentSessions,
  activeSessionId,
  onSelectSession,
  stats,
  adminApiKey,
  onAdminKeyChange,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const [showAllRecent, setShowAllRecent] = useState(false);
  const [keyEditorOpen, setKeyEditorOpen] = useState(false);
  const [showKeyText, setShowKeyText] = useState(false);

  const visibleRecent = showAllRecent
    ? recentSessions
    : recentSessions.slice(0, 4);

  const content = (
    <div className="flex h-full flex-col bg-[#0E0E12] text-[#F4F4F5]">
      {/* Brand Header */}
      <div className="flex items-center justify-between px-4 pb-3 pt-4">
        <button
          type="button"
          onClick={() => {
            onSelectSection("home");
            onCloseMobile();
          }}
          className="flex items-center gap-2.5 text-left transition-opacity hover:opacity-90"
        >
          <HexagonLogo className="h-5 w-5 shrink-0" />
          <span className="text-sm font-semibold tracking-tight text-white">
            Research Assistant
          </span>
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-lg p-1 text-[#71717A] hover:bg-white/[0.06] hover:text-white lg:hidden"
          aria-label="Close sidebar"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* New Research Button */}
      <div className="px-3 pb-3">
        <button
          type="button"
          onClick={() => {
            onNewResearch();
            onCloseMobile();
          }}
          className="flex w-full items-center gap-2.5 rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3 py-2 text-xs font-medium text-[#F4F4F5] transition-colors hover:border-white/[0.15] hover:bg-[#22222A]"
        >
          <Plus className="h-3.5 w-3.5 text-[#A1A1AA]" />
          <span>New research</span>
        </button>
      </div>

      {/* Primary Navigation */}
      <nav aria-label="Workspace navigation" className="space-y-0.5 px-2.5">
        {NAV_ITEMS.map(({ id, label, Icon }) => {
          const isActive = activeSection === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => {
                onSelectSection(id);
                onCloseMobile();
              }}
              className={`flex w-full items-center justify-between rounded-xl px-3 py-2 text-[13px] transition-colors ${
                isActive
                  ? "bg-white/[0.08] font-medium text-white"
                  : "text-[#A1A1AA] hover:bg-white/[0.04] hover:text-[#F4F4F5]"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <Icon
                  className={`h-4 w-4 ${
                    isActive ? "text-white" : "text-[#71717A]"
                  }`}
                />
                <span>{label}</span>
              </span>
              {id === "documents" && stats && (
                <span className="rounded-full bg-white/[0.06] px-2 py-0.5 font-mono text-[10px] text-[#A1A1AA] tabular-nums">
                  {stats.chunk_count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Recent Research History */}
      <div className="mt-6 flex min-h-0 flex-1 flex-col border-t border-white/[0.06] px-2.5 pt-4">
        <div className="mb-2 flex items-center justify-between px-2">
          <span className="text-[11px] font-medium text-[#71717A]">
            Recent research
          </span>
          {recentSessions.length > 4 && (
            <button
              type="button"
              onClick={() => setShowAllRecent((prev) => !prev)}
              className="inline-flex items-center gap-0.5 text-[11px] text-[#71717A] transition-colors hover:text-[#E4E4E7]"
            >
              <span>{showAllRecent ? "Show less" : "See all"}</span>
              <ArrowRight className="h-3 w-3" />
            </button>
          )}
        </div>

        <div className="flex-1 space-y-0.5 overflow-y-auto pr-0.5">
          {visibleRecent.length === 0 ? (
            <div className="flex items-center gap-2 px-2 py-2 text-xs text-[#52525B]">
              <History className="h-3.5 w-3.5 shrink-0" />
              <span>No recent queries yet</span>
            </div>
          ) : (
            visibleRecent.map((item) => {
              const selected =
                activeSection === "research" && activeSessionId === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelectSession(item);
                    onCloseMobile();
                  }}
                  title={item.query}
                  className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                    selected
                      ? "bg-white/[0.08] text-white"
                      : "text-[#A1A1AA] hover:bg-white/[0.04] hover:text-[#F4F4F5]"
                  }`}
                >
                  <FileText className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
                  <span className="truncate">{item.query}</span>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Workspace Footer / Admin Key Control */}
      <div className="relative border-t border-white/[0.06] p-3">
        {keyEditorOpen && (
          <div className="panel-surface mb-2.5 rounded-xl p-3 shadow-2xl">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#A1A1AA]">
                Admin X-API-Key
              </span>
              <span className="text-[10px] text-[#71717A]">sessionStorage</span>
            </div>
            <div className="relative">
              <input
                type={showKeyText ? "text" : "password"}
                value={adminApiKey}
                onChange={(e) => onAdminKeyChange(e.target.value)}
                placeholder="RESEARCH_API_KEY"
                autoComplete="off"
                className="w-full rounded-lg border border-white/[0.1] bg-[#0B0B0F] py-1.5 pl-2.5 pr-8 font-mono text-xs text-[#F4F4F5] placeholder-[#52525B] focus:border-white/25 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowKeyText((prev) => !prev)}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-[#71717A] hover:text-white"
                aria-label="Toggle API key visibility"
              >
                {showKeyText ? (
                  <EyeOff className="h-3.5 w-3.5" />
                ) : (
                  <Eye className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>
        )}

        <button
          type="button"
          onClick={() => setKeyEditorOpen((prev) => !prev)}
          className="flex w-full items-center justify-between rounded-xl px-2 py-2 text-left transition-colors hover:bg-white/[0.04]"
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-white/[0.1] bg-[#1A1A20] font-mono text-[11px] font-semibold text-white">
              RA
            </div>
            <div className="min-w-0">
              <p className="truncate text-xs font-medium text-[#F4F4F5]">
                Research Workspace
              </p>
              <p className="flex items-center gap-1.5 truncate text-[11px] text-[#71717A]">
                <KeyRound className="h-2.5 w-2.5 shrink-0" />
                <span>{adminApiKey ? "Admin key set" : "Public mode"}</span>
              </p>
            </div>
          </div>
          <ChevronRight
            className={`h-3.5 w-3.5 shrink-0 text-[#71717A] transition-transform ${
              keyEditorOpen ? "rotate-90" : ""
            }`}
          />
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside className="hidden w-[252px] shrink-0 border-r border-white/[0.07] lg:block">
        <div className="sticky top-0 h-screen">{content}</div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 h-full w-[264px] border-r border-white/[0.08] bg-[#0E0E12] shadow-2xl">
            {content}
          </aside>
        </div>
      )}
    </>
  );
}
