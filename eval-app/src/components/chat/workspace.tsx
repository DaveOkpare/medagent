"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import clsx from "clsx";
import { AlertTriangle, BookOpen, Check, ClipboardList, FileText, Gavel, Lock, Loader2, Send, UserRound } from "lucide-react";
import { ClaimButton } from "@/components/claim-button";
import { AddMessageForm } from "./add-message";
import { CriteriaPanel, type CustomForm } from "./criteria-panel";
import { ContextPanel, JudgePanel, RubricsPanel, ScenarioPanel } from "./side-panels";
import { SegmentDivider, TurnBubble } from "./transcript";
import type { ChatWorkspaceProps, RatingMap } from "./types";
import { Pill, ProgressBar } from "@/components/ui";
import { formatScore, scoreVerdicts } from "@/lib/scoring";
import { formatOutcome } from "@/lib/format";
import { isEngineerOnly } from "@/lib/turn-criteria";
import { turnLabel } from "@/lib/added-turns";
import type { TurnCriterion, Verdict } from "@/lib/types";

type Tab = "criteria" | "scenario" | "rubrics" | "context" | "judge";

const TABS: { id: Tab; label: string; hint: string; icon: typeof ClipboardList }[] = [
  { id: "criteria", label: "Criteria", hint: "Criteria: mark what this message got right or wrong", icon: ClipboardList },
  { id: "scenario", label: "Scenario", hint: "Scenario: the brief this part of the chat was written from", icon: FileText },
  { id: "rubrics", label: "Rubrics", hint: "Rubrics: the whole checklist for this part of the chat, and where each item applied", icon: BookOpen },
  { id: "context", label: "Record", hint: "Record: the patient, and the visits, labs, imaging and prescriptions behind this chat", icon: UserRound },
  { id: "judge", label: "Judge", hint: "Judge: the automatic score for this message and the drafts it rejected", icon: Gavel },
];

const MARK_KEYS: Record<string, Verdict> = { m: "met", n: "not_met", a: "na" };

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  return !!el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName));
}

async function request(url: string, method: string, body?: unknown): Promise<string | null> {
  const res = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (res.ok) return null;
  return ((await res.json().catch(() => ({}))) as { error?: string }).error ?? "Something went wrong.";
}

export function ChatWorkspace(props: ChatWorkspaceProps) {
  const { sessionKey, turns, segments, review, viewer } = props;
  const router = useRouter();
  const [selected, setSelected] = useState(Math.min(Math.max(props.initialTurn, 0), turns.length - 1));
  const [tab, setTab] = useState<Tab>("criteria");
  const [composeAfter, setComposeAfter] = useState<number | null>(null);
  const [activeCriterion, setActiveCriterion] = useState(0);
  const [ratings, setRatings] = useState<RatingMap>(review.ratings);
  const [commentOpenFor, setCommentOpenFor] = useState<string | null>(null);
  const [adding, setAdding] = useState<CustomForm | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [editToken, setEditToken] = useState(0);
  const [confirmSubmit, setConfirmSubmit] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const known = useMemo(() => new Set(props.knownSessionKeys), [props.knownSessionKeys]);

  const submitted = review.submittedAt !== null;
  const canRate = viewer.canRate && !submitted;
  const turn = turns[selected];
  const criteria = review.criteria[turn.index] ?? [];
  const segmentIndex = Math.max(0, segments.findIndex((s) => s.segment_id === turn.segment_id));
  const segment = segments[segmentIndex];

  const { total, rated } = useMemo(() => {
    let all = 0;
    let done = 0;
    for (const [index, list] of Object.entries(review.criteria)) {
      const required = list.filter((c) => !(viewer.toolChecksOptional && isEngineerOnly(c.category)));
      all += required.length;
      done += required.filter((c) => ratings[`${index}:${c.id}`]).length;
    }
    return { total: all, rated: done };
  }, [review.criteria, ratings, viewer.toolChecksOptional]);

  const sideScores = useMemo(() => {
    const items = { assistant: [] as { weight: number; verdict: Verdict | null }[], patient: [] as { weight: number; verdict: Verdict | null }[] };
    for (const [index, list] of Object.entries(review.criteria)) {
      for (const c of list) items[c.side].push({ weight: c.weight, verdict: ratings[`${index}:${c.id}`]?.verdict ?? null });
    }
    return { assistant: scoreVerdicts(items.assistant), patient: scoreVerdicts(items.patient) };
  }, [review.criteria, ratings]);

  const flash = useCallback((message: string) => {
    setToast(message);
    window.setTimeout(() => setToast(null), 4000);
  }, []);

  const select = useCallback((index: number, scroll = true) => {
    const clamped = Math.min(Math.max(index, 0), turns.length - 1);
    setSelected(clamped);
    setAdding(null);
    setCommentOpenFor(null);
    window.history.replaceState(null, "", `?turn=${clamped}`);
    if (scroll) document.getElementById(`turn-${clamped}`)?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [turns.length]);

  useEffect(() => {
    const list = review.criteria[turns[selected].index] ?? [];
    const firstOpen = list.findIndex((c) => !ratings[`${turns[selected].index}:${c.id}`]);
    setActiveCriterion(firstOpen >= 0 ? firstOpen : 0);
    // only when the message changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected]);

  useEffect(() => {
    document.getElementById(`turn-${selected}`)?.scrollIntoView({ block: "center" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const mark = useCallback(
    async (criterion: TurnCriterion, verdict: Verdict | null) => {
      if (!canRate) return;
      const key = `${turn.index}:${criterion.id}`;
      const before = ratings[key];
      setRatings((current) => {
        const next = { ...current };
        if (verdict === null) delete next[key];
        else next[key] = { verdict, comment: before?.comment ?? "" };
        return next;
      });
      const problem = await request(`/api/chats/${sessionKey}/ratings`, "PUT", { turnIndex: turn.index, criterionId: criterion.id, verdict, comment: before?.comment ?? "" });
      if (problem) {
        flash(problem);
        setRatings((current) => (before ? { ...current, [key]: before } : Object.fromEntries(Object.entries(current).filter(([k]) => k !== key))));
        return;
      }
      if (verdict !== null) {
        const next = criteria.findIndex((c, i) => i > activeCriterion && !ratings[`${turn.index}:${c.id}`]);
        if (next >= 0) setActiveCriterion(next);
      }
    },
    [canRate, turn.index, ratings, sessionKey, flash, criteria, activeCriterion],
  );

  const comment = useCallback(
    async (criterion: TurnCriterion, text: string) => {
      const key = `${turn.index}:${criterion.id}`;
      const current = ratings[key];
      if (!current) return flash("Mark the criterion first, then comment.");
      setRatings({ ...ratings, [key]: { ...current, comment: text } });
      const problem = await request(`/api/chats/${sessionKey}/ratings`, "PUT", { turnIndex: turn.index, criterionId: criterion.id, verdict: current.verdict, comment: text });
      if (problem) flash(problem);
    },
    [turn.index, ratings, sessionKey, flash],
  );

  const saveCustom = useCallback(
    async (form: CustomForm): Promise<string | null> => {
      const body = { turnIndex: turn.index, text: form.text, weight: form.weight, category: form.category };
      const problem = form.id
        ? await request(`/api/chats/${sessionKey}/criteria/${encodeURIComponent(form.id)}`, "PATCH", body)
        : await request(`/api/chats/${sessionKey}/criteria`, "POST", body);
      if (problem) return problem;
      setAdding(null);
      router.refresh();
      return null;
    },
    [turn.index, sessionKey, router],
  );

  const deleteCustom = useCallback(
    async (criterion: TurnCriterion) => {
      const problem = await request(`/api/chats/${sessionKey}/criteria/${encodeURIComponent(criterion.id)}`, "DELETE");
      if (problem) return flash(problem);
      router.refresh();
    },
    [sessionKey, router, flash],
  );

  const submit = useCallback(async () => {
    setSubmitting(true);
    const problem = await request(`/api/chats/${sessionKey}/submit`, "POST");
    setSubmitting(false);
    setConfirmSubmit(false);
    if (problem) return flash(problem);
    router.refresh();
  }, [sessionKey, router, flash]);

  const jumpSegment = useCallback(
    (delta: number) => {
      const target = segments[segmentIndex + delta];
      if (!target) return;
      const first = turns.findIndex((t) => t.segment_id === target.segment_id);
      if (first >= 0) select(first);
    },
    [segments, segmentIndex, turns, select],
  );

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.metaKey || event.ctrlKey || event.altKey || isTyping(event.target)) return;
      const key = event.key;
      if (key === "j") select(selected + 1);
      else if (key === "k") select(selected - 1);
      else if (key === "]") jumpSegment(1);
      else if (key === "[") jumpSegment(-1);
      else if (key === "ArrowDown" || key === "ArrowUp") {
        event.preventDefault();
        setActiveCriterion((i) => Math.min(Math.max(i + (key === "ArrowDown" ? 1 : -1), 0), Math.max(criteria.length - 1, 0)));
      } else if (/^[1-9]$/.test(key)) setActiveCriterion(Math.min(Number(key) - 1, Math.max(criteria.length - 1, 0)));
      else if (MARK_KEYS[key] && criteria[activeCriterion]) void mark(criteria[activeCriterion], MARK_KEYS[key]);
      else if (key === "x" && criteria[activeCriterion]) void mark(criteria[activeCriterion], null);
      else if (key === "c" && criteria[activeCriterion] && canRate) {
        event.preventDefault();
        setCommentOpenFor(criteria[activeCriterion].id);
      } else if (key === "+" && viewer.canRate && !submitted) {
        event.preventDefault();
        setTab("criteria");
        setAdding({ id: null, text: "", weight: 5, category: "clinician_added" });
      } else if (key === "e" && viewer.canEdit) {
        event.preventDefault();
        setEditToken((n) => n + 1);
      } else if (key === "Escape") {
        setAdding(null);
        setCommentOpenFor(null);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selected, select, jumpSegment, criteria, activeCriterion, mark, canRate, viewer.canRate, viewer.canEdit, submitted]);

  const categories = useMemo(() => {
    const set = new Set<string>(["clinician_added"]);
    for (const c of segment.rubric[turn.role === "user" ? "user_agent" : "ai_agent"]) set.add(c.category);
    return [...set];
  }, [segment, turn.role]);

  const turnsBySegment = segments.map((s) => turns.filter((t) => t.segment_id === s.segment_id));
  const incomplete = total - rated;

  return (
    <div className="mx-auto max-w-[1700px] px-4 py-4 sm:px-6">
      <header className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/patients/${props.patientId}`} className="text-lg font-semibold text-ink hover:text-accent">{props.patient.name}</Link>
            <span className="text-sm text-ink-muted">{props.patient.age} y · {props.patient.sex} · {props.patient.nationality}</span>
            <Pill>{sessionKey.split("_")[1]}</Pill>
            {props.isFixture && <Pill tone="warn" title="Built from a real brief and rubric; the dialogue and judge scores are simulated">Sample data</Pill>}
            {submitted && <Pill tone="ok"><Lock className="h-3 w-3" />Submitted</Pill>}
          </div>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-4">
          <div className="w-44">
            <div className="mb-1 flex justify-between text-[11px] text-ink-muted"><span>Your marks</span><span className="tabular-nums">{rated} / {total}</span></div>
            <ProgressBar value={rated} max={total} tone="ok" label="Criteria marked" />
          </div>
          <div className="hidden gap-3 text-xs text-ink-muted md:flex">
            <span title="Your marks so far, scored with the corpus rule">Assistant <b className="text-ink">{formatScore(sideScores.assistant.score)}</b></span>
            <span>Patient <b className="text-ink">{formatScore(sideScores.patient.score)}</b></span>
          </div>
          {viewer.canClaim && <ClaimButton url={`/api/chats/${sessionKey}/claim`} label="Review this chat" className="btn-primary h-9" />}
          {viewer.canRate && !submitted && (
            confirmSubmit ? (
              <span className="flex items-center gap-2">
                <button onClick={submit} disabled={submitting} className="btn-primary h-9">{submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />} Lock my review</button>
                <button onClick={() => setConfirmSubmit(false)} className="btn-subtle h-9">Cancel</button>
              </span>
            ) : (
              <button onClick={() => (incomplete === 0 ? setConfirmSubmit(true) : flash(`${incomplete} criteria are still unmarked.`))} className={clsx("h-9", incomplete === 0 ? "btn-primary" : "btn-ghost")} title={incomplete === 0 ? "Submit your review" : `${incomplete} criteria still unmarked`}>
                <Send className="h-4 w-4" /> Submit review
              </button>
            )
          )}
        </div>
      </header>

      <div className="mb-3 flex gap-1.5 overflow-x-auto pb-1" role="tablist" aria-label="Segments">
        {segments.map((s, i) => {
          const list = turnsBySegment[i];
          const done = list.reduce((n, t) => n + (review.criteria[t.index] ?? []).filter((c) => ratings[`${t.index}:${c.id}`]).length, 0);
          const all = list.reduce((n, t) => n + (review.criteria[t.index]?.length ?? 0), 0);
          return (
            <button key={s.segment_id} role="tab" aria-selected={i === segmentIndex} onClick={() => select(Math.max(0, turns.findIndex((t) => t.segment_id === s.segment_id)))} className={clsx("flex shrink-0 items-center gap-2 rounded-lg border px-3 py-1.5 text-left text-xs", i === segmentIndex ? "border-accent bg-accent/8 text-ink" : "border-border text-ink-muted hover:bg-surface-2")}>
              <span className="font-semibold">{s.segment_id}</span>
              <span className="max-w-[16rem] truncate">{s.discussion_type}</span>
              <span className="tabular-nums text-ink-faint">{done}/{all}</span>
            </button>
          );
        })}
      </div>

      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(340px,40%)] lg:grid-cols-[minmax(0,1fr)_460px]">
        <div ref={transcriptRef} className="min-w-0 space-y-4 pb-24">
          {turns.map((t, position) => {
            const previous = turns[position - 1];
            const showDivider = segments.length > 1 && (!previous || previous.segment_id !== t.segment_id);
            const seg = segments.find((s) => s.segment_id === t.segment_id);
            return (
              <div key={t.index} className="space-y-4">
                {showDivider && seg && <SegmentDivider id={seg.segment_id} label={seg.discussion_type ?? ""} outcome={formatOutcome(seg.expected_outcome)} active={seg.segment_id === turn.segment_id} onOpen={() => { select(position, false); setTab("scenario"); }} />}
                <TurnBubble
                  sessionKey={sessionKey}
                  turn={t}
                  selected={position === selected}
                  criteria={review.criteria[t.index] ?? []}
                  ratings={ratings}
                  edit={props.turnEdits[t.index]}
                  patientId={props.patientId}
                  known={known}
                  isEngineer={viewer.isEngineer}
                  canEdit={viewer.canEdit && !submitted}
                  canChangeAdded={t.added?.authorRaterId === viewer.raterId || viewer.isAdmin}
                  onAddAfter={() => setComposeAfter(t.index)}
                  editToken={editToken}
                  onSelect={() => select(position, false)}
                />
                {composeAfter === t.index && <AddMessageForm sessionKey={sessionKey} afterTurnIndex={t.index} followsRole={t.role} onDone={() => setComposeAfter(null)} />}
              </div>
            );
          })}
          <p className="pt-2 text-center text-xs text-ink-faint">End of conversation · {turns.length} messages · {props.runModels.assistant ? `assistant model ${props.runModels.assistant}` : ""}</p>
        </div>

        <aside className="md:sticky md:top-[4.5rem] md:max-h-[calc(100vh-5.5rem)] md:self-start">
          <div className="card flex max-h-[inherit] flex-col overflow-hidden">
            <div className="flex shrink-0 border-b border-border" role="tablist">
              {TABS.map(({ id, label, hint, icon: Icon }) => (
                <button key={id} role="tab" aria-selected={tab === id} aria-label={hint} title={hint} onClick={() => setTab(id)} className={clsx("tab flex-1 justify-center px-2", tab === id && "tab-active")}>
                  <Icon className="h-3.5 w-3.5" /> <span className={tab === id ? "" : "hidden xl:inline"}>{label}</span>
                  {id === "criteria" && criteria.length > 0 && <span className="rounded-full bg-surface-2 px-1.5 text-[10px] tabular-nums">{criteria.length}</span>}
                </button>
              ))}
            </div>
            <div className="min-h-0 flex-1 overflow-y-auto p-4">
              {tab === "criteria" && (
                <CriteriaPanel
                  criteria={criteria}
                  ratings={ratings}
                  turnIndex={turn.index}
                  activeIndex={activeCriterion}
                  canRate={canRate}
                  canAdd={canRate}
                  turnLabel={turnLabel(turn)}
                  sessionKey={sessionKey}
                  criterionEdits={props.criterionEdits}
                  toolChecksOptional={viewer.toolChecksOptional}
                  toolChecksHidden={!viewer.isEngineer}
                  categories={categories}
                  commentOpenFor={commentOpenFor}
                  adding={adding}
                  setActiveIndex={setActiveCriterion}
                  setCommentOpenFor={setCommentOpenFor}
                  setAdding={setAdding}
                  onMark={mark}
                  onComment={comment}
                  onSaveCustom={saveCustom}
                  onDeleteCustom={deleteCustom}
                />
              )}
              {tab === "scenario" && <ScenarioPanel segment={segment} sessionKey={sessionKey} edit={props.briefEdits[segment.segment_id]} canEdit={viewer.canEdit && !submitted} />}
              {tab === "rubrics" && <RubricsPanel segment={segment} turns={turns} showTools={viewer.isEngineer} onJump={(i) => { select(i); setTab("criteria"); }} />}
              {tab === "context" && <ContextPanel patient={props.patient} patientId={props.patientId} segment={segment} encounters={props.encounters} turn={turn} turns={turns} known={known} />}
              {tab === "judge" && <JudgePanel turn={turn} models={props.runModels} isFixture={props.isFixture} />}
            </div>
            <div className="flex shrink-0 items-center justify-between border-t border-border bg-surface-2/50 px-3 py-1.5 text-[11px] text-ink-muted">
              <span><kbd>j</kbd> <kbd>k</kbd> message · <kbd>m</kbd> <kbd>n</kbd> <kbd>a</kbd> mark · <kbd>?</kbd> all keys</span>
              <span className="tabular-nums">{selected + 1}/{turns.length}</span>
            </div>
          </div>
        </aside>
      </div>

      {toast && (
        <div role="status" className="fixed bottom-5 left-1/2 z-40 flex -translate-x-1/2 items-center gap-2 rounded-lg bg-ink px-4 py-2.5 text-sm text-canvas shadow-lift">
          <AlertTriangle className="h-4 w-4" /> {toast}
        </div>
      )}
    </div>
  );
}
