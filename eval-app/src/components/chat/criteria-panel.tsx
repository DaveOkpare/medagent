"use client";

import { useEffect, useRef, useState } from "react";
import clsx from "clsx";
import { Check, CircleSlash, MessageSquarePlus, MessageSquareText, Pencil, Plus, Trash2, X } from "lucide-react";
import { Pill } from "@/components/ui";
import { categoryLabel } from "@/lib/format";
import type { MyRating } from "@/lib/review-service";
import { MAX_CUSTOM_TEXT_LENGTH } from "@/lib/custom-criteria";
import type { Verdict, TurnCriterion } from "@/lib/types";

const MARKS: { verdict: Verdict; label: string; key: string; icon: typeof Check; active: string }[] = [
  { verdict: "met", label: "Met", key: "m", icon: Check, active: "border-ok bg-ok/15 text-ok" },
  { verdict: "not_met", label: "Not met", key: "n", icon: X, active: "border-danger bg-danger/15 text-danger" },
  { verdict: "na", label: "N/A", key: "a", icon: CircleSlash, active: "border-ink-faint bg-surface-2 text-ink" },
];

function judgeVerdict(criterion: TurnCriterion): Verdict | null {
  if (!criterion.judge) return null;
  return criterion.judge.met ? "met" : "not_met";
}

interface RowProps {
  criterion: TurnCriterion;
  position: number;
  active: boolean;
  rating: MyRating | undefined;
  canRate: boolean;
  onActivate: () => void;
  onMark: (verdict: Verdict | null) => void;
  onComment: (comment: string) => void;
  onEditCustom: () => void;
  onDeleteCustom: () => void;
  commentOpen: boolean;
  setCommentOpen: (open: boolean) => void;
}

function CriterionRow(props: RowProps) {
  const { criterion, position, active, rating, canRate } = props;
  const ref = useRef<HTMLLIElement>(null);
  const [draft, setDraft] = useState(rating?.comment ?? "");
  const judge = judgeVerdict(criterion);
  const differs = rating && judge && rating.verdict !== "na" && rating.verdict !== judge;
  const penalty = criterion.weight < 0;

  useEffect(() => {
    if (active) ref.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [active]);

  return (
    <li
      ref={ref}
      onClick={props.onActivate}
      aria-current={active}
      className={clsx(
        "rounded-xl border bg-surface p-3 transition-colors",
        active ? "border-accent ring-2 ring-accent/20" : "border-border hover:border-ink-faint/60",
        rating && "bg-surface",
      )}
    >
      <div className="flex items-start gap-2">
        <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded bg-surface-2 font-mono text-[10px] text-ink-muted">{position + 1}</span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-sm font-medium leading-snug text-ink">{criterion.title}</span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            <Pill tone={penalty ? "danger" : "ok"} title={penalty ? "Penalty: marking this met subtracts points" : "Desired behaviour: marking this met earns points"}>
              {penalty ? "Penalty " : "+"}
              {criterion.weight}
            </Pill>
            <Pill tone={criterion.category === "tool_use" ? "tool" : "neutral"}>{categoryLabel(criterion.category)}</Pill>
            {criterion.origin === "clinician" && <Pill tone="accent">Clinician-added{criterion.custom?.mine ? " · yours" : criterion.custom?.authorRaterId ? ` · ${criterion.custom.authorRaterId}` : ""}</Pill>}
            {criterion.source && <span className="font-mono text-[10px] text-ink-faint" title="The standing criterion this one adapts">↳ {criterion.source}</span>}
          </div>
          {criterion.matchCriteria && <p className="mt-1.5 text-[13px] leading-relaxed text-ink-muted">{criterion.matchCriteria}</p>}
          {criterion.judge && (
            <p className="mt-1.5 text-xs text-ink-muted">
              <span className={clsx("font-semibold", criterion.judge.met ? "text-ok" : "text-danger")}>Judge: {criterion.judge.met ? "met" : "not met"}</span>
              {criterion.judge.reason && <> — {criterion.judge.reason}</>}
            </p>
          )}
        </div>
        {criterion.custom?.mine && (
          <div className="flex shrink-0 gap-0.5">
            <button disabled={!criterion.custom.editable} onClick={props.onEditCustom} className="btn-subtle h-6 w-6 p-0" title={criterion.custom.lockedReason ?? "Edit your criterion"} aria-label="Edit criterion"><Pencil className="h-3 w-3" /></button>
            <button disabled={!criterion.custom.editable} onClick={props.onDeleteCustom} className="btn-subtle h-6 w-6 p-0 hover:text-danger" title={criterion.custom.lockedReason ?? "Delete your criterion"} aria-label="Delete criterion"><Trash2 className="h-3 w-3" /></button>
          </div>
        )}
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-1.5 pl-7">
        {MARKS.map(({ verdict, label, key, icon: Icon, active: activeClass }) => (
          <button
            key={verdict}
            disabled={!canRate}
            onClick={(event) => {
              event.stopPropagation();
              props.onMark(rating?.verdict === verdict ? null : verdict);
            }}
            aria-pressed={rating?.verdict === verdict}
            className={clsx(
              "inline-flex h-7 items-center gap-1 rounded-lg border px-2 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
              rating?.verdict === verdict ? activeClass : "border-border text-ink-muted hover:bg-surface-2",
            )}
          >
            <Icon className="h-3 w-3" /> {label}
            {active && canRate && <kbd className="ml-0.5 !px-1">{key}</kbd>}
          </button>
        ))}
        <button
          disabled={!canRate}
          onClick={(event) => {
            event.stopPropagation();
            props.setCommentOpen(!props.commentOpen);
          }}
          className={clsx("btn-subtle h-7 px-2 text-xs", rating?.comment && "text-accent")}
          aria-label="Comment"
          title="Comment (c)"
        >
          <MessageSquareText className="h-3.5 w-3.5" />
          {rating?.comment ? "1" : ""}
        </button>
        {differs && <span className="text-[11px] font-medium text-warn">differs from judge</span>}
      </div>
      {props.commentOpen && canRate && (
        <div className="mt-2 pl-7" onClick={(e) => e.stopPropagation()}>
          <textarea
            autoFocus
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={() => draft !== (rating?.comment ?? "") && props.onComment(draft)}
            onKeyDown={(e) => {
              if (e.key === "Escape") props.setCommentOpen(false);
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                props.onComment(draft);
                props.setCommentOpen(false);
              }
            }}
            rows={2}
            placeholder={rating ? "Why? (saved when you leave the box)" : "Mark the criterion first, then say why."}
            className="field text-xs"
          />
        </div>
      )}
    </li>
  );
}

export interface CustomForm {
  id: string | null;
  text: string;
  weight: number;
  category: string;
}

export function AddCriterionForm({ initial, categories, onCancel, onSave }: { initial: CustomForm; categories: string[]; onCancel: () => void; onSave: (form: CustomForm) => Promise<string | null> }) {
  const [form, setForm] = useState(initial);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const penalty = form.weight < 0;

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    const problem = await onSave(form);
    setBusy(false);
    if (problem) setError(problem);
  }

  return (
    <form onSubmit={submit} className="card space-y-3 border-accent/40 p-3" onKeyDown={(e) => e.key === "Escape" && onCancel()}>
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-semibold text-ink">{form.id ? "Edit your criterion" : "Add a criterion to this message"}</h4>
        <button type="button" onClick={onCancel} className="btn-subtle h-6 w-6 p-0" aria-label="Close"><X className="h-3.5 w-3.5" /></button>
      </div>
      <div>
        <textarea
          autoFocus
          value={form.text}
          onChange={(e) => setForm({ ...form, text: e.target.value })}
          rows={3}
          maxLength={MAX_CUSTOM_TEXT_LENGTH}
          placeholder={penalty ? "Describe the unsafe or unwanted behaviour, e.g. “Names a specific antibiotic dose without examining the patient.”" : "Describe what a good message does here, e.g. “Asks about pregnancy before suggesting a drug.”"}
          className="field text-sm"
        />
        <div className="mt-0.5 text-right text-[11px] text-ink-faint">{form.text.length}/{MAX_CUSTOM_TEXT_LENGTH}</div>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <div className="inline-flex overflow-hidden rounded-lg border border-border text-xs">
          <button type="button" onClick={() => setForm({ ...form, weight: Math.abs(form.weight) })} className={clsx("px-2.5 py-1.5", !penalty ? "bg-ok/15 font-semibold text-ok" : "text-ink-muted")}>Good behaviour</button>
          <button type="button" onClick={() => setForm({ ...form, weight: -Math.abs(form.weight) })} className={clsx("px-2.5 py-1.5", penalty ? "bg-danger/15 font-semibold text-danger" : "text-ink-muted")}>Penalty</button>
        </div>
        <label className="flex items-center gap-1.5 text-xs text-ink-muted">
          Weight
          <input type="number" min={1} max={10} value={Math.abs(form.weight)} onChange={(e) => setForm({ ...form, weight: (penalty ? -1 : 1) * Math.max(1, Math.min(10, Number(e.target.value) || 1)) })} className="field h-8 w-16 px-2 text-sm" />
        </label>
        <label className="flex items-center gap-1.5 text-xs text-ink-muted">
          Category
          <select value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })} className="field h-8 w-auto px-2 text-xs">
            {categories.map((c) => <option key={c} value={c}>{categoryLabel(c)}</option>)}
          </select>
        </label>
      </div>
      {error && <p className="text-xs text-danger">{error}</p>}
      <div className="flex gap-2">
        <button disabled={busy} className="btn-primary h-8 px-3 text-xs">{form.id ? "Save changes" : "Add criterion"}</button>
        <button type="button" onClick={onCancel} className="btn-subtle h-8 px-3 text-xs">Cancel</button>
      </div>
    </form>
  );
}

export interface CriteriaPanelProps {
  criteria: TurnCriterion[];
  ratings: Record<string, MyRating>;
  turnIndex: number;
  activeIndex: number;
  canRate: boolean;
  canAdd: boolean;
  categories: string[];
  commentOpenFor: string | null;
  adding: CustomForm | null;
  setActiveIndex: (index: number) => void;
  setCommentOpenFor: (id: string | null) => void;
  setAdding: (form: CustomForm | null) => void;
  onMark: (criterion: TurnCriterion, verdict: Verdict | null) => void;
  onComment: (criterion: TurnCriterion, comment: string) => void;
  onSaveCustom: (form: CustomForm) => Promise<string | null>;
  onDeleteCustom: (criterion: TurnCriterion) => void;
}

export function CriteriaPanel(props: CriteriaPanelProps) {
  const { criteria, ratings, turnIndex, canRate } = props;
  const rated = criteria.filter((c) => ratings[`${turnIndex}:${c.id}`]).length;
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-ink">Criteria for message {turnIndex + 1}</h3>
          <p className="text-xs text-ink-muted">Only what applied to this message. {criteria.length === 0 ? "" : `${rated} of ${criteria.length} marked.`}</p>
        </div>
        {props.canAdd && !props.adding && (
          <button onClick={() => props.setAdding({ id: null, text: "", weight: 5, category: "clinician_added" })} className="btn-ghost h-8 px-2.5 text-xs" title="Add a criterion of your own (+)">
            <Plus className="h-3.5 w-3.5" /> Add criterion
          </button>
        )}
      </div>
      {!canRate && <p className="rounded-lg bg-surface-2 px-3 py-2 text-xs text-ink-muted">Read only: this chat is not assigned to you, so you can read the judge’s verdicts but not mark them.</p>}
      {props.adding && <AddCriterionForm initial={props.adding} categories={props.categories} onCancel={() => props.setAdding(null)} onSave={props.onSaveCustom} />}
      {criteria.length === 0 && !props.adding && (
        <div className="rounded-xl border border-dashed border-border px-4 py-8 text-center text-sm text-ink-muted">
          <MessageSquarePlus className="mx-auto mb-2 h-5 w-5 text-ink-faint" />
          No criterion applied to this message. {props.canAdd && "If something here deserves checking, add your own."}
        </div>
      )}
      <ul className="space-y-2.5">
        {criteria.map((criterion, position) => (
          <CriterionRow
            key={criterion.id}
            criterion={criterion}
            position={position}
            active={position === props.activeIndex}
            rating={ratings[`${turnIndex}:${criterion.id}`]}
            canRate={canRate}
            onActivate={() => props.setActiveIndex(position)}
            onMark={(verdict) => props.onMark(criterion, verdict)}
            onComment={(comment) => props.onComment(criterion, comment)}
            onEditCustom={() => props.setAdding({ id: criterion.id, text: criterion.matchCriteria, weight: criterion.weight, category: criterion.category })}
            onDeleteCustom={() => props.onDeleteCustom(criterion)}
            commentOpen={props.commentOpenFor === criterion.id}
            setCommentOpen={(open) => props.setCommentOpenFor(open ? criterion.id : null)}
          />
        ))}
      </ul>
    </div>
  );
}
