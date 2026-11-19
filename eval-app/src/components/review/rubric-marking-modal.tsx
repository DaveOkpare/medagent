"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import clsx from "clsx";
import { CheckCircle2, Loader2, Lock, Plus } from "lucide-react";
import { formatCategory, groupBySideAndCategory, SIDES, SIDE_LABEL } from "@/lib/rubrics";
import { formatScore, scoreVerdicts, type ScoreResult } from "@/lib/scoring";
import type { SessionCriterion, Side } from "@/lib/types";
import type { CustomCriterionInput } from "@/lib/custom-criteria";
import { CriterionForm } from "./criterion-form";
import { CriterionRow, type RowNavigation } from "./criterion-row";
import { ModalShell } from "./rubric-verdict-modal";
import type { RubricRatings } from "./use-rubric-ratings";
import type { SessionCriteria } from "./use-session-criteria";

type SideFilter = Side | "all";

const SIDE_FILTERS: { key: SideFilter; label: string }[] = [
  { key: "all", label: "Both sides" },
  { key: "assistant", label: SIDE_LABEL.assistant },
  { key: "patient", label: SIDE_LABEL.patient },
];

function scoreSide(criteria: SessionCriterion[], ratings: RubricRatings["ratings"], side: Side): ScoreResult {
  return scoreVerdicts(
    criteria
      .filter((c) => c.side === side)
      .map((c) => ({ weight: c.weight, verdict: ratings[c.id]?.verdict ?? null })),
  );
}

function SideScore({ side, result }: { side: Side; result: ScoreResult }) {
  return (
    <div
      className="min-w-0 flex-1 rounded-lg border border-border bg-surface px-3 py-2"
      title="earned = sum of weights of met criteria; available = sum of positive weights of applicable criteria; score = earned / available, clipped to 0–100%"
    >
      <p className="label">{SIDE_LABEL[side]}</p>
      <p className="mt-0.5 flex items-baseline gap-2">
        <span className="text-lg font-semibold text-ink">{formatScore(result.score)}</span>
        <span className="text-xs text-ink-faint">
          earned {result.earned} / available {result.available}
        </span>
      </p>
    </div>
  );
}

function Toolbar({
  sideFilter,
  onSideFilter,
  unratedOnly,
  onUnratedOnly,
  onAddCriterion,
}: {
  sideFilter: SideFilter;
  onSideFilter: (filter: SideFilter) => void;
  unratedOnly: boolean;
  onUnratedOnly: (value: boolean) => void;
  onAddCriterion: (() => void) | null;
}) {
  return (
    <div className="flex flex-wrap items-center gap-3 border-b border-border px-4 py-2">
      <div className="flex items-center gap-1 rounded-lg border border-border bg-surface p-1">
        {SIDE_FILTERS.map((f) => (
          <button
            key={f.key}
            onClick={() => onSideFilter(f.key)}
            aria-pressed={sideFilter === f.key}
            className={clsx(
              "rounded-md px-2.5 py-1 text-xs font-medium transition-colors",
              sideFilter === f.key ? "bg-surface-2 text-ink" : "text-ink-muted hover:text-ink",
            )}
          >
            {f.label}
          </button>
        ))}
      </div>
      <label className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-ink-muted">
        <input type="checkbox" checked={unratedOnly} onChange={(e) => onUnratedOnly(e.target.checked)} />
        Unrated only
      </label>
      {onAddCriterion && (
        <button type="button" className="btn-ghost h-8 px-2.5 text-xs" onClick={onAddCriterion}>
          <Plus className="h-3.5 w-3.5" /> Add criterion
        </button>
      )}
      <p className="ml-auto hidden text-[11px] text-ink-faint lg:block">
        Keys on a row: <kbd>M</kbd> met · <kbd>N</kbd> not met · <kbd>A</kbd> n/a · <kbd>X</kbd> clear · <kbd>C</kbd>{" "}
        comment · <kbd>J</kbd>/<kbd>K</kbd> next/previous
      </p>
    </div>
  );
}

function Footer({
  rating,
  unratedCount,
  onSubmit,
}: {
  rating: RubricRatings;
  unratedCount: number;
  onSubmit: () => void;
}) {
  const { saveState, error, submittedAt } = rating;
  return (
    <div className="flex shrink-0 flex-wrap items-center gap-3 border-t border-border bg-surface-2/40 px-4 py-2.5">
      <span className="text-xs text-ink-muted">
        {saveState === "saving" && (
          <span className="inline-flex items-center gap-1">
            <Loader2 className="h-3 w-3 animate-spin" /> Saving…
          </span>
        )}
        {saveState === "saved" && <span className="text-ok">Saved</span>}
        {saveState === "error" && <span className="text-danger">Save failed</span>}
      </span>
      {error && <span className="text-xs text-danger">{error}</span>}
      <div className="ml-auto flex items-center gap-3">
        {submittedAt ? (
          <span className="inline-flex items-center gap-1.5 text-sm font-medium text-ok">
            <Lock className="h-4 w-4" /> Submitted {new Date(submittedAt).toLocaleString()} — locked
          </span>
        ) : (
          <>
            {unratedCount > 0 && <span className="text-xs text-ink-faint">{unratedCount} unrated</span>}
            <button className="btn-primary h-9" disabled={unratedCount > 0} onClick={onSubmit}>
              <CheckCircle2 className="h-4 w-4" /> Submit review
            </button>
          </>
        )}
      </div>
    </div>
  );
}

/**
 * The reviewer's own marking window: every criterion that applies to the
 * session (generic for each side plus the session's theme lists), grouped by
 * side then category, each markable Met / Not met / N/A with an optional
 * comment. The score at the top updates live and uses scoring.ts, the same
 * rule the export uses.
 */
export function RubricMarkingModal({
  sessionId,
  raterId,
  themes,
  sessionCriteria,
  rating,
  onClose,
}: {
  sessionId: string;
  raterId: string;
  /** The session's discussion types, offered as tags on a new criterion. */
  themes: string[];
  sessionCriteria: SessionCriteria;
  rating: RubricRatings;
  onClose: () => void;
}) {
  const { criteria } = sessionCriteria;
  const { ratings, submittedAt, setVerdict, saveComment, submit, forget } = rating;
  const [formMode, setFormMode] = useState<"closed" | "adding">("closed");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const pendingFocusId = useRef<string | null>(null);
  const [sideFilter, setSideFilter] = useState<SideFilter>("all");
  const [unratedOnly, setUnratedOnly] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);
  const locked = submittedAt !== null;

  const unratedCount = criteria.filter((c) => !ratings[c.id]).length;
  const scores = useMemo(
    () => Object.fromEntries(SIDES.map((side) => [side, scoreSide(criteria, ratings, side)])) as Record<Side, ScoreResult>,
    [criteria, ratings],
  );
  const groups = groupBySideAndCategory(
    criteria.filter((c) => (sideFilter === "all" || c.side === sideFilter) && (!unratedOnly || !ratings[c.id])),
  );

  function rowElements(): HTMLElement[] {
    return Array.from(listRef.current?.querySelectorAll<HTMLElement>("[data-criterion-id]") ?? []);
  }

  function neighbourId(criterionId: string, delta: number): string | null {
    const rows = rowElements();
    const index = rows.findIndex((row) => row.dataset.criterionId === criterionId);
    return rows[index + delta]?.dataset.criterionId ?? null;
  }

  // Synchronous on purpose: rapid key presses must land on the row just moved
  // to. A neighbour stays in the DOM even when the row just marked drops out
  // of the "Unrated only" view.
  function focusRow(criterionId: string | null) {
    if (criterionId === null) return;
    const row = rowElements().find((el) => el.dataset.criterionId === criterionId);
    row?.focus();
    row?.scrollIntoView({ block: "nearest" });
  }

  useEffect(() => {
    focusRow(rowElements()[0]?.dataset.criterionId ?? null);
    // The other rater may have added criteria since the page loaded.
    void sessionCriteria.refresh();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps -- once, on open

  useEffect(() => {
    if (pendingFocusId.current === null) return;
    focusRow(pendingFocusId.current);
    pendingFocusId.current = null;
  }, [criteria]); // eslint-disable-line react-hooks/exhaustive-deps -- focus runs after the new row renders

  async function addCriterion(input: CustomCriterionInput) {
    const created = await sessionCriteria.add(input);
    setSideFilter("all");
    setUnratedOnly(false);
    pendingFocusId.current = created.id;
    setFormMode("closed");
  }

  async function editCriterion(criterionId: string, input: CustomCriterionInput) {
    await sessionCriteria.update(criterionId, input);
    setEditingId(null);
  }

  async function deleteCriterion(criterion: SessionCriterion) {
    if (!window.confirm("Delete this criterion and your rating of it?")) return;
    setActionError(null);
    try {
      await sessionCriteria.remove(criterion.id);
      forget(criterion.id);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "Request failed.");
      await sessionCriteria.refresh();
    }
  }

  function navigate(criterionId: string, direction: RowNavigation) {
    focusRow(neighbourId(criterionId, direction === "next" ? 1 : -1));
  }

  function onVerdict(criterionId: string, verdict: Parameters<typeof setVerdict>[1], advance: boolean) {
    // Resolve the next row before the update: with "Unrated only" on, the row
    // just marked drops out of the list.
    const nextId = advance ? neighbourId(criterionId, 1) : null;
    setVerdict(criterionId, verdict);
    focusRow(nextId);
  }

  async function onSubmit() {
    const message = `Submit your review of ${sessionId}? Your ${criteria.length} ratings are locked once submitted.`;
    if (!window.confirm(message)) return;
    if (!(await submit())) await sessionCriteria.refresh();
  }

  return (
    <ModalShell
      widthClass="max-w-4xl"
      label={`Rubric rating for ${sessionId}`}
      onClose={onClose}
      title={
        <span className="flex items-center gap-2">
          Rubric rating · {sessionId}
          <span className="chip py-0 font-mono text-[10px]" title="Your rater id, stored on every rating">
            {raterId}
          </span>
          <span className="text-xs font-normal text-ink-faint">
            {criteria.length - unratedCount} / {criteria.length} rated
          </span>
        </span>
      }
    >
      <div className="flex shrink-0 gap-3 border-b border-border bg-surface-2/40 px-4 py-3">
        {SIDES.map((side) => (
          <SideScore key={side} side={side} result={scores[side]} />
        ))}
      </div>
      <Toolbar
        sideFilter={sideFilter}
        onSideFilter={setSideFilter}
        unratedOnly={unratedOnly}
        onUnratedOnly={setUnratedOnly}
        onAddCriterion={locked ? null : () => setFormMode("adding")}
      />
      {formMode === "adding" && (
        <div className="shrink-0 border-b border-border px-4 py-3">
          <CriterionForm themes={themes} submitLabel="Add criterion" onSubmit={addCriterion} onCancel={() => setFormMode("closed")} />
        </div>
      )}

      <div ref={listRef} className="min-h-0 flex-1 overflow-y-auto px-4 pb-4">
        {actionError && <p className="pt-2 text-xs text-danger">{actionError}</p>}
        {groups.length === 0 && (
          <p className="p-8 text-center text-sm text-ink-muted">
            {unratedOnly ? "Every criterion in this view is rated." : "No criteria apply to this session."}
          </p>
        )}
        {groups.map(({ side, categories }) => (
          <section key={side}>
            <h3 className="sticky top-0 z-20 -mx-4 border-b border-border bg-surface px-4 py-2 text-sm font-semibold text-ink">
              {SIDE_LABEL[side]}
            </h3>
            {categories.map(({ category, criteria: items }) => (
              <div key={category}>
                <h4 className="sticky top-[37px] z-10 -mx-4 bg-surface-2 px-4 py-1 text-[11px] font-semibold uppercase tracking-wide text-ink-faint">
                  {formatCategory(category)} · {items.length}
                </h4>
                <ul className="space-y-2 py-2">
                  {items.map((criterion) =>
                    editingId === criterion.id ? (
                      <li key={criterion.id}>
                        <CriterionForm
                          initial={{
                            text: criterion.matchCriteria,
                            side: criterion.side,
                            weight: criterion.weight,
                            theme: criterion.theme,
                          }}
                          themes={themes}
                          submitLabel="Save changes"
                          onSubmit={(input) => editCriterion(criterion.id, input)}
                          onCancel={() => setEditingId(null)}
                        />
                      </li>
                    ) : (
                      <CriterionRow
                        key={criterion.id}
                        criterion={criterion}
                        entry={ratings[criterion.id]}
                        locked={locked}
                        onVerdict={(verdict, advance) => onVerdict(criterion.id, verdict, advance)}
                        onComment={(comment) => saveComment(criterion.id, comment)}
                        onNavigate={(direction) => navigate(criterion.id, direction)}
                        onEdit={() => setEditingId(criterion.id)}
                        onDelete={() => void deleteCriterion(criterion)}
                      />
                    ),
                  )}
                </ul>
              </div>
            ))}
          </section>
        ))}
      </div>

      <Footer rating={rating} unratedCount={unratedCount} onSubmit={onSubmit} />
    </ModalShell>
  );
}
