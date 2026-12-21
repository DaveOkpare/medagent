"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import clsx from "clsx";
import { AlertTriangle, Check, Loader2 } from "lucide-react";
import type { RecordValidation } from "@/lib/validation-service";
import type { ValidationEntityType, ValidationStatus } from "@/lib/store/rows";

async function sendValidation(entityType: ValidationEntityType, entityKey: string, status: ValidationStatus | null, comment: string) {
  const res = await fetch("/api/validations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entityType, entityKey, status, comment }),
  });
  if (res.ok) return null;
  return ((await res.json().catch(() => ({}))) as { error?: string }).error ?? "Could not save.";
}

interface Props {
  entityType: ValidationEntityType;
  entityKey: string;
  summary?: RecordValidation;
  compact?: boolean;
}

/** Valid / Issue buttons for one EMR record. An issue needs a note; clicking the active choice clears it. */
export function ValidationControl({ entityType, entityKey, summary, compact }: Props) {
  const router = useRouter();
  const [noting, setNoting] = useState(false);
  const [comment, setComment] = useState(summary?.myComment ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mine = summary?.mine ?? null;

  async function apply(status: ValidationStatus | null, note = "") {
    setBusy(true);
    setError(null);
    const problem = await sendValidation(entityType, entityKey, status, note);
    setBusy(false);
    if (problem) return setError(problem);
    setNoting(false);
    router.refresh();
  }

  const button = "inline-flex items-center gap-1 rounded-lg border px-2 text-xs font-medium transition-colors disabled:opacity-50 " + (compact ? "h-7" : "h-8 px-2.5");
  return (
    <div className="inline-flex flex-col items-start gap-1.5">
      <div className="inline-flex items-center gap-1.5">
        <button
          type="button"
          disabled={busy}
          onClick={() => apply(mine === "valid" ? null : "valid")}
          aria-pressed={mine === "valid"}
          className={clsx(button, mine === "valid" ? "border-ok bg-ok/12 text-ok" : "border-border text-ink-muted hover:bg-surface-2")}
        >
          {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : <Check className="h-3 w-3" />} Valid
          {summary && summary.valid > 0 && <span className="tabular-nums opacity-70">{summary.valid}</span>}
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => (mine === "issue" ? apply(null) : setNoting(true))}
          aria-pressed={mine === "issue"}
          className={clsx(button, mine === "issue" ? "border-danger bg-danger/12 text-danger" : "border-border text-ink-muted hover:bg-surface-2")}
        >
          <AlertTriangle className="h-3 w-3" /> Issue
          {summary && summary.issue > 0 && <span className="tabular-nums opacity-70">{summary.issue}</span>}
        </button>
      </div>
      {mine === "issue" && summary?.myComment && !noting && <p className="max-w-sm text-xs text-ink-muted">“{summary.myComment}”</p>}
      {noting && (
        <div className="card w-80 space-y-2 p-3">
          <textarea autoFocus value={comment} onChange={(e) => setComment(e.target.value)} rows={3} placeholder="What is wrong with this record?" className="field" />
          {error && <p className="text-xs text-danger">{error}</p>}
          <div className="flex gap-2">
            <button onClick={() => apply("issue", comment)} className="btn-primary h-8 px-3 text-xs">
              Flag issue
            </button>
            <button onClick={() => setNoting(false)} className="btn-subtle h-8 px-3 text-xs">
              Cancel
            </button>
          </div>
        </div>
      )}
      {!noting && error && <p className="text-xs text-danger">{error}</p>}
    </div>
  );
}
