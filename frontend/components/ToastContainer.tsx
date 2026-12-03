"use client";

import { AlertCircle, CheckCircle2, X } from "lucide-react";
import { ToastItem } from "@/lib/api";

interface ToastContainerProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastContainer({ toasts, onDismiss }: ToastContainerProps) {
  if (toasts.length === 0) return null;

  return (
    <div
      aria-live="polite"
      className="fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2 px-4 sm:px-0"
    >
      {toasts.map((toast) => {
        const isSuccess = toast.type === "success";
        return (
          <div
            key={toast.id}
<<<<<<< HEAD
            className="panel-surface flex items-start gap-2.5 rounded-2xl px-4 py-3 shadow-2xl backdrop-blur-md"
          >
            {isSuccess ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#34D399]" />
=======
            className="panel-surface flex items-start gap-2.5 rounded-xl px-4 py-3 shadow-2xl backdrop-blur-md"
          >
            {isSuccess ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#10B981]" />
>>>>>>> hf/main
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            )}
            <div className="min-w-0 flex-1">
<<<<<<< HEAD
              <p className="text-xs font-medium text-white">{toast.title}</p>
              {toast.message && (
                <p className="mt-0.5 break-words text-[11px] leading-relaxed text-[#A1A1AA]">
=======
              <p className="text-xs font-medium text-[#F1F5F9]">{toast.title}</p>
              {toast.message && (
                <p className="mt-0.5 break-words text-[11px] leading-relaxed text-[#94A3B8]">
>>>>>>> hf/main
                  {toast.message}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
<<<<<<< HEAD
              className="rounded p-0.5 text-[#71717A] transition-colors hover:text-white"
=======
              className="rounded p-0.5 text-[#64748B] transition-colors hover:text-[#F1F5F9]"
>>>>>>> hf/main
              aria-label="Dismiss notification"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
