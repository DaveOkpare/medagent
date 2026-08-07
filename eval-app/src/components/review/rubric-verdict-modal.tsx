"use client";

import { useEffect } from "react";
import clsx from "clsx";
import { Ban, Check, ListChecks, Minus, X } from "lucide-react";
import type { ChatTurn, TurnRubricVerdict } from "@/lib/types";

/** met=true always awards this criterion's own signed weight (a negative-lead-in
 * criterion being met means the bad thing happened, so it's a penalty); met=false
 * awards 0 regardless of polarity; met=null is excluded entirely — see
 * schema.rubrics.RubricVerdict's own docstring for why this is the whole formula. */
function scoreContribution(v: TurnRubricVerdict): number {
  return v.met === true ? v.weight : 0;
}

function VerdictRow({ v }: { v: TurnRubricVerdict }) {
  const icon =
    v.met === null ? (
      <Minus className="h-3.5 w-3.5 text-ink-faint" />
    ) : v.met ? (
      v.weight > 0 ? (
        <Check className="h-3.5 w-3.5 text-ok" />
      ) : (
        <Ban className="h-3.5 w-3.5 text-danger" />
      )
    ) : (
      <X className="h-3.5 w-3.5 text-ink-faint" />
    );

  return (
    <li
      className={clsx(
        "flex items-start gap-2.5 rounded-lg border p-2.5",
        v.met === null
          ? "border-border bg-surface-2/40 opacity-60"
          : v.met && v.weight > 0
            ? "border-ok/25 bg-ok/5"
            : v.met && v.weight < 0
              ? "border-danger/25 bg-danger/5"
              : "border-border bg-surface-2/40",
      )}
    >
      <span className="mt-0.5 shrink-0">{icon}</span>
      <div className="min-w-0 flex-1">
        <p className="text-xs leading-relaxed text-ink-muted">{v.matchCriteria}</p>
        <div className="mt-1 flex items-center gap-2 text-[11px] text-ink-faint">
          <span className="font-mono">{v.id}</span>
          <span>·</span>
          <span>{v.category}</span>
          <span>·</span>
          <span>
            weight {v.weight > 0 ? "+" : ""}
            {v.weight}
          </span>
          {v.met !== null && (
            <>
              <span>·</span>
              <span className={clsx("font-medium", scoreContribution(v) !== 0 ? (scoreContribution(v) > 0 ? "text-ok" : "text-danger") : "text-ink-faint")}>
                {scoreContribution(v) > 0 ? "+" : ""}
                {scoreContribution(v)} pts
              </span>
            </>
          )}
        </div>
      </div>
    </li>
  );
}

export function RubricVerdictModal({ turn, onClose }: { turn: ChatTurn; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const verdicts = turn.rubricVerdicts ?? [];
  const applicable = verdicts.filter((v) => v.met !== null);
  const total = applicable.reduce((sum, v) => sum + scoreContribution(v), 0);
  const maxPossible = applicable.filter((v) => v.weight > 0).reduce((sum, v) => sum + v.weight, 0);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onClick={onClose}
      role="presentation"
    >
      <div
        className="max-h-[85vh] w-full max-w-lg overflow-hidden rounded-xl border border-border bg-surface shadow-card"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label={`Rubric scores for turn ${turn.turnIndex}`}
      >
        <div className="flex items-center gap-2 border-b border-border px-4 py-3">
          <ListChecks className="h-4 w-4 text-accent" />
          <p className="text-sm font-semibold text-ink">
            Rubric scores · #{turn.turnIndex} · {turn.role === "user" ? "Patient" : "AI assistant"}
          </p>
          <button onClick={onClose} className="btn-subtle ml-auto h-7 w-7 p-0" title="Close" aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </div>

        {verdicts.length === 0 ? (
          <p className="p-6 text-center text-sm text-ink-muted">
            Not yet scored — no judge has run against this turn yet.
          </p>
        ) : (
          <>
            <div className="flex items-center justify-between border-b border-border bg-surface-2/40 px-4 py-2.5">
              <span className="text-xs text-ink-faint">
                {applicable.length} applicable of {verdicts.length} candidate criteria
              </span>
              <span className="text-sm font-semibold text-ink">
                {total > 0 ? "+" : ""}
                {total} <span className="font-normal text-ink-faint">/ {maxPossible} pts</span>
              </span>
            </div>
            <ul className="max-h-[60vh] space-y-2 overflow-y-auto p-4">
              {verdicts.map((v) => (
                <VerdictRow key={v.id} v={v} />
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
}
