"use client";

import { useEffect, type ReactNode } from "react";
import clsx from "clsx";
import { Ban, Check, ListChecks, Minus, X } from "lucide-react";
import { contribution, scoreVerdicts, verdictFromMet } from "@/lib/scoring";
import type { ChatTurn, TurnRubricVerdict } from "@/lib/types";

/** Shared modal chrome for every rubric window: the judge's per-turn verdicts
 * below, and the reviewer's own marking window in rubric-marking-modal.tsx.
 * Escape closes it, except that Escape inside a text field only leaves the
 * field, so a half-typed comment is not lost by a stray key. */
export function ModalShell({
  title,
  label,
  onClose,
  widthClass = "max-w-lg",
  children,
}: {
  title: ReactNode;
  label: string;
  onClose: () => void;
  widthClass?: string;
  children: ReactNode;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const active = document.activeElement;
      if (active instanceof HTMLTextAreaElement || active instanceof HTMLInputElement) {
        active.blur();
        return;
      }
      onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onClick={onClose}
      role="presentation"
    >
      <div
        className={clsx(
          "flex max-h-[88vh] w-full flex-col overflow-hidden rounded-xl border border-border bg-surface shadow-card",
          widthClass,
        )}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label={label}
      >
        <div className="flex shrink-0 items-center gap-2 border-b border-border px-4 py-3">
          <ListChecks className="h-4 w-4 text-accent" />
          <div className="min-w-0 flex-1 text-sm font-semibold text-ink">{title}</div>
          <button onClick={onClose} className="btn-subtle h-7 w-7 p-0" title="Close" aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

/** A criterion's signed weight. Penalties (negative weights) are spelled out in
 * red so a reviewer cannot mistake "met" on one for a good outcome. */
export function WeightBadge({ weight }: { weight: number }) {
  const isPenalty = weight < 0;
  return (
    <span
      className={clsx(
        "inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold",
        isPenalty ? "bg-danger/15 text-danger" : "bg-ok/10 text-ok",
      )}
      title={
        isPenalty
          ? "Penalty: if this is met, its negative weight is subtracted from the score"
          : "Weight: points earned if this is met"
      }
    >
      {weight > 0 ? "+" : ""}
      {weight}
      {isPenalty && <span className="font-sans text-[10px] uppercase tracking-wide">penalty</span>}
    </span>
  );
}

function VerdictRow({ v }: { v: TurnRubricVerdict }) {
  const points = contribution(v.weight, verdictFromMet(v.met));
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
              <span className={clsx("font-medium", points !== 0 ? (points > 0 ? "text-ok" : "text-danger") : "text-ink-faint")}>
                {points > 0 ? "+" : ""}
                {points} pts
              </span>
            </>
          )}
        </div>
      </div>
    </li>
  );
}

/** The live judge's verdicts for one turn (read-only). The reviewer's own
 * session-level marking is in rubric-marking-modal.tsx. */
export function RubricVerdictModal({ turn, onClose }: { turn: ChatTurn; onClose: () => void }) {
  const verdicts = turn.rubricVerdicts ?? [];
  const { earned, available, applicable } = scoreVerdicts(
    verdicts.map((v) => ({ weight: v.weight, verdict: verdictFromMet(v.met) })),
  );

  return (
    <ModalShell
      title={`Rubric scores · #${turn.turnIndex} · ${turn.role === "user" ? "Patient" : "AI assistant"}`}
      label={`Rubric scores for turn ${turn.turnIndex}`}
      onClose={onClose}
    >
      {verdicts.length === 0 ? (
        <p className="p-6 text-center text-sm text-ink-muted">
          Not yet scored — no judge has run against this turn yet.
        </p>
      ) : (
        <>
          <div className="flex items-center justify-between border-b border-border bg-surface-2/40 px-4 py-2.5">
            <span className="text-xs text-ink-faint">
              {applicable} applicable of {verdicts.length} candidate criteria
            </span>
            <span className="text-sm font-semibold text-ink">
              {earned > 0 ? "+" : ""}
              {earned} <span className="font-normal text-ink-faint">/ {available} pts</span>
            </span>
          </div>
          <ul className="min-h-0 flex-1 space-y-2 overflow-y-auto p-4">
            {verdicts.map((v) => (
              <VerdictRow key={v.id} v={v} />
            ))}
          </ul>
        </>
      )}
    </ModalShell>
  );
}
