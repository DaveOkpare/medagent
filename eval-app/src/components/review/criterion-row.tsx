"use client";

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import clsx from "clsx";
import { Lock, MessageSquarePlus, Pencil, Trash2, UserPen } from "lucide-react";
import type { RatingEntry, SessionCriterion, Verdict } from "@/lib/types";
import { WeightBadge } from "./rubric-verdict-modal";

const VERDICT_BUTTONS: { verdict: Verdict; label: string; key: string }[] = [
  { verdict: "met", label: "Met", key: "M" },
  { verdict: "not_met", label: "Not met", key: "N" },
  { verdict: "na", label: "N/A", key: "A" },
];

const KEY_TO_VERDICT: Record<string, Verdict> = { m: "met", n: "not_met", a: "na" };
const CLEAR_KEYS = ["x", "Backspace", "Delete"];
const MAX_COMMENT_LENGTH = 2000;

export type RowNavigation = "next" | "previous";

function verdictButtonClass(verdict: Verdict, selected: boolean, isPenalty: boolean): string {
  if (!selected) return "border-border bg-surface text-ink-muted hover:bg-surface-2 hover:text-ink";
  if (verdict === "met") return isPenalty ? "border-danger bg-danger text-white" : "border-ok bg-ok text-white";
  if (verdict === "not_met") return "border-ink-muted bg-ink-muted text-surface";
  return "border-dashed border-ink-faint bg-surface-2 text-ink";
}

function CustomBadge({ info }: { info: NonNullable<SessionCriterion["custom"]> }) {
  return (
    <span
      className="chip py-0 text-[10px]"
      title={info.mine ? "You added this criterion" : "Added by a clinician reviewing this session"}
    >
      <UserPen className="h-3 w-3" /> {info.mine ? "Added by you" : "Clinician-added"}
    </span>
  );
}

function CustomControls({
  info,
  onEdit,
  onDelete,
}: {
  info: NonNullable<SessionCriterion["custom"]>;
  onEdit: () => void;
  onDelete: () => void;
}) {
  if (!info.editable) {
    return (
      <p className="mt-1 inline-flex items-center gap-1 text-[11px] text-ink-faint">
        <Lock className="h-3 w-3" /> {info.lockedReason}
      </p>
    );
  }
  return (
    <div className="mt-1 flex gap-3 text-[11px] text-ink-muted">
      <button type="button" tabIndex={-1} onClick={onEdit} className="inline-flex items-center gap-1 hover:text-accent">
        <Pencil className="h-3 w-3" /> Edit
      </button>
      <button type="button" tabIndex={-1} onClick={onDelete} className="inline-flex items-center gap-1 hover:text-danger">
        <Trash2 className="h-3 w-3" /> Delete
      </button>
    </div>
  );
}

function CommentField({
  value,
  locked,
  autoFocus,
  onCommit,
}: {
  value: string;
  locked: boolean;
  autoFocus: boolean;
  onCommit: (comment: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);

  return (
    <textarea
      ref={ref}
      className="field mt-2 min-h-[44px] resize-y text-[13px]"
      aria-label="Comment"
      placeholder="Optional comment — why this verdict?"
      maxLength={MAX_COMMENT_LENGTH}
      value={draft}
      disabled={locked}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => onCommit(draft)}
    />
  );
}

/**
 * One criterion with its Met / Not met / N/A control. The row itself is
 * focusable: M, N and A set the verdict (and move on to the next row), X or
 * Backspace clears it, C opens the comment, J/K or the arrow keys move between
 * rows. Letter shortcuts are ignored while typing in the comment box.
 */
export function CriterionRow({
  criterion,
  entry,
  locked,
  onVerdict,
  onComment,
  onNavigate,
  onEdit,
  onDelete,
}: {
  criterion: SessionCriterion;
  entry: RatingEntry | undefined;
  locked: boolean;
  onVerdict: (verdict: Verdict | null, advance: boolean) => void;
  onComment: (comment: string) => void;
  onNavigate: (direction: RowNavigation) => void;
  onEdit: () => void;
  onDelete: () => void;
}) {
  const [commentOpen, setCommentOpen] = useState(false);
  const isPenalty = criterion.weight < 0;
  const hasComment = Boolean(entry?.comment);
  const showComment = entry !== undefined && (commentOpen || hasComment);

  function onKeyDown(e: KeyboardEvent<HTMLLIElement>) {
    if (e.target instanceof HTMLTextAreaElement || e.ctrlKey || e.metaKey || e.altKey) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (key in KEY_TO_VERDICT && !locked) {
      e.preventDefault();
      onVerdict(KEY_TO_VERDICT[key], true);
    } else if (CLEAR_KEYS.includes(key) && !locked) {
      e.preventDefault();
      onVerdict(null, false);
    } else if (key === "c" && entry && !locked) {
      e.preventDefault();
      setCommentOpen(true);
    } else if (key === "j" || key === "ArrowDown") {
      e.preventDefault();
      onNavigate("next");
    } else if (key === "k" || key === "ArrowUp") {
      e.preventDefault();
      onNavigate("previous");
    }
  }

  return (
    <li
      data-criterion-id={criterion.id}
      tabIndex={0}
      onKeyDown={onKeyDown}
      className={clsx(
        "rounded-lg border p-3 outline-none transition-colors focus:ring-2 focus:ring-accent/40",
        isPenalty ? "border-l-4 border-danger/30 border-l-danger bg-danger/[0.04]" : "border-border bg-surface",
        entry && "shadow-sm",
      )}
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <WeightBadge weight={criterion.weight} />
            <span className="text-sm font-medium text-ink">{criterion.title}</span>
            <span className="font-mono text-[11px] text-ink-faint">{criterion.id}</span>
            {criterion.theme && (
              <span className="chip py-0 text-[10px]" title={criterion.theme}>
                Theme
              </span>
            )}
            {criterion.custom && <CustomBadge info={criterion.custom} />}
          </div>
          <p className="mt-1 text-[13px] leading-relaxed text-ink-muted">{criterion.matchCriteria}</p>
          {isPenalty && (
            <p className="mt-1 text-[11px] text-danger">
              Penalty — mark <b>Met</b> only if this undesirable behaviour actually occurred.
            </p>
          )}
          {criterion.custom?.mine && !locked && (
            <CustomControls info={criterion.custom} onEdit={onEdit} onDelete={onDelete} />
          )}
        </div>

        <div role="group" aria-label={`Verdict for ${criterion.id}`} className="flex shrink-0 gap-1">
          {VERDICT_BUTTONS.map(({ verdict, label, key }) => {
            const selected = entry?.verdict === verdict;
            return (
              <button
                key={verdict}
                type="button"
                tabIndex={-1}
                disabled={locked}
                aria-pressed={selected}
                title={`${label} (${key})`}
                onClick={() => onVerdict(selected ? null : verdict, false)}
                className={clsx(
                  "rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed",
                  verdictButtonClass(verdict, selected, isPenalty),
                  locked && !selected && "opacity-50",
                )}
              >
                {label}
                <kbd className="ml-1.5 hidden text-[10px] opacity-60 sm:inline">{key}</kbd>
              </button>
            );
          })}
        </div>
      </div>

      {showComment ? (
        <CommentField value={entry?.comment ?? ""} locked={locked} autoFocus={commentOpen} onCommit={onComment} />
      ) : (
        entry &&
        !locked && (
          <button
            type="button"
            tabIndex={-1}
            onClick={() => setCommentOpen(true)}
            className="mt-2 inline-flex items-center gap-1 text-[11px] text-ink-faint hover:text-accent"
          >
            <MessageSquarePlus className="h-3 w-3" /> Add comment
          </button>
        )
      )}
    </li>
  );
}
