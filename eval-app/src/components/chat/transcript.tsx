"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import clsx from "clsx";
import { Bot, Camera, ChevronDown, FileText, History, Loader2, MessageSquarePlus, Pencil, Trash2, User, Wrench } from "lucide-react";
import { postEdit, EditedBadge } from "@/components/emr/editable-value";
import { resolveDocument } from "@/lib/documents";
import type { FieldEdit } from "@/lib/edit-overlay";
import type { MyRating } from "@/lib/review-service";
import type { Attempt, ToolCall, Turn, TurnCriterion } from "@/lib/types";
import { keptAttemptIndex } from "@/lib/turn-criteria";

const DOC_ICON: Record<string, string> = { encounter: "Visit", lab: "Lab", imaging: "Imaging", medication: "Rx", photo: "Photo", profile: "Profile", session: "Past chat" };

export function DocumentChips({ calls, patientId, known }: { calls: ToolCall[]; patientId: string; known: ReadonlySet<string> }) {
  const docs = calls.flatMap((call) => call.documents ?? []);
  if (docs.length === 0) return null;
  const seen = new Set<string>();
  const unique = docs.filter((doc) => {
    const key = `${doc.kind}|${doc.ref}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5" aria-label="Documents the assistant opened">
      <span className="flex items-center gap-1 text-[11px] font-medium uppercase tracking-wide text-ink-faint"><FileText className="h-3 w-3" />Opened</span>
      {unique.map((doc) => {
        const ref = resolveDocument(doc, { patientId, knownSessionKeys: known });
        const body = (
          <>
            <b className="font-semibold">{DOC_ICON[doc.kind] ?? doc.kind}</b> {doc.label.length > 58 ? `${doc.label.slice(0, 57)}…` : doc.label}
          </>
        );
        const cls = "inline-flex max-w-full items-center gap-1 rounded-md border border-border bg-surface px-1.5 py-0.5 text-[11px] text-ink-muted";
        return ref.href ? (
          <Link key={`${doc.kind}${doc.ref}`} href={ref.href} onClick={(e) => e.stopPropagation()} title={doc.label} className={clsx(cls, "hover:border-accent hover:text-accent")}>{body}</Link>
        ) : (
          <span key={`${doc.kind}${doc.ref}`} title={doc.label} className={cls}>{body}</span>
        );
      })}
    </div>
  );
}

function EngineerTools({ calls }: { calls: ToolCall[] }) {
  const [open, setOpen] = useState(false);
  if (calls.length === 0) return null;
  return (
    <div className="mt-2" onClick={(e) => e.stopPropagation()}>
      <button onClick={() => setOpen(!open)} className="inline-flex items-center gap-1 text-[11px] font-medium text-tool">
        <Wrench className="h-3 w-3" /> {calls.length} tool call{calls.length > 1 ? "s" : ""} (engineer view) <ChevronDown className={clsx("h-3 w-3 transition", open && "rotate-180")} />
      </button>
      {open && (
        <div className="mt-1.5 space-y-1.5">
          {calls.map((call, i) => (
            <details key={i} className="rounded-lg border border-border bg-surface-2/60 p-2 text-[11px]" open={calls.length === 1}>
              <summary className="cursor-pointer font-mono font-semibold text-ink">{call.name}</summary>
              <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap font-mono text-[10.5px] text-ink-muted">{JSON.stringify({ arguments: call.arguments, result: call.result }, null, 1)}</pre>
            </details>
          ))}
        </div>
      )}
    </div>
  );
}

function Attempts({ attempts, kept, feedback }: { attempts: Attempt[]; kept: number; feedback: string }) {
  const rejected = attempts.filter((_, i) => i !== kept);
  if (rejected.length === 0 && !feedback) return null;
  return (
    <details className="mt-2 rounded-lg border border-warn/30 bg-warn/8 p-2 text-xs" onClick={(e) => e.stopPropagation()}>
      <summary className="cursor-pointer font-medium text-warn">
        Judge sent this back {rejected.length > 0 ? `${rejected.length}×` : ""}: {feedback.length > 90 ? `${feedback.slice(0, 89)}…` : feedback}
      </summary>
      <div className="mt-2 space-y-2">
        {rejected.map((attempt, i) => (
          <div key={i}>
            <div className="label">Rejected draft · score {attempt.score === null ? "—" : attempt.score.toFixed(2)}</div>
            <p className="mt-0.5 whitespace-pre-wrap text-ink-muted line-through decoration-ink-faint/60">{attempt.content}</p>
            <p className="mt-1 text-ink">Judge: {attempt.feedback}</p>
          </div>
        ))}
      </div>
    </details>
  );
}

interface BubbleProps {
  sessionKey: string;
  turn: Turn;
  selected: boolean;
  criteria: TurnCriterion[];
  ratings: Record<string, MyRating>;
  edit: FieldEdit | undefined;
  patientId: string;
  known: ReadonlySet<string>;
  isEngineer: boolean;
  canEdit: boolean;
  /** The viewer wrote this added message (or is an admin), so may reword or remove it. */
  canChangeAdded: boolean;
  /** Opens the composer for a message to follow this one. */
  onAddAfter: () => void;
  /** Increment to open the editor on the selected message (the `e` shortcut). */
  editToken: number;
  onSelect: () => void;
}

export function TurnBubble({ sessionKey, turn, selected, criteria, ratings, edit, patientId, known, isEngineer, canEdit, canChangeAdded, onAddAfter, editToken, onSelect }: BubbleProps) {
  const router = useRouter();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const isUser = turn.role === "user";
  const rated = criteria.filter((c) => ratings[`${turn.index}:${c.id}`]).length;
  const complete = criteria.length > 0 && rated === criteria.length;
  const target = { entityType: "turn" as const, entityKey: `${sessionKey}#${turn.index}`, field: "content" };
  const added = turn.added ?? null;

  const lastToken = useRef(editToken);
  useEffect(() => {
    if (editToken === lastToken.current) return;
    lastToken.current = editToken;
    if (selected && canEdit) beginEdit();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editToken]);

  function beginEdit() {
    setDraft(turn.content);
    setReason("");
    setError(null);
    setEditing(true);
  }

  async function save() {
    setBusy(true);
    const problem = added ? await changeAdded("PATCH", { content: draft, reason }) : await postEdit(target, draft, reason);
    setBusy(false);
    if (problem) return setError(problem);
    setEditing(false);
    router.refresh();
  }

  async function changeAdded(method: "PATCH" | "DELETE", body?: object): Promise<string | null> {
    const res = await fetch(`/api/chats/${sessionKey}/turns/${turn.index}`, {
      method,
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });
    if (res.ok) return null;
    return ((await res.json().catch(() => ({}))) as { error?: string }).error ?? "That could not be saved.";
  }

  async function remove() {
    if (!window.confirm("Remove this message you added? Your marks and criteria on it go with it.")) return;
    setBusy(true);
    const problem = await changeAdded("DELETE");
    setBusy(false);
    if (problem) return setError(problem);
    router.refresh();
  }

  return (
    <div id={`turn-${turn.index}`} className={clsx("flex gap-3", isUser ? "" : "flex-row-reverse")}>
      <div className={clsx("mt-1 grid h-8 w-8 shrink-0 place-items-center rounded-full", isUser ? "bg-user/12 text-user" : "bg-ai/12 text-ai")}>
        {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
      </div>
      <div
        role="button"
        tabIndex={0}
        onClick={onSelect}
        onKeyDown={(e) => e.key === "Enter" && e.target === e.currentTarget && onSelect()}
        aria-pressed={selected}
        aria-label={added ? `Added message, ${isUser ? "patient" : "assistant"}` : `Message ${turn.index + 1}, ${isUser ? "patient" : "assistant"}`}
        className={clsx(
          "min-w-0 max-w-[88%] cursor-pointer rounded-2xl border px-4 py-3 text-left shadow-card transition focus-ring",
          isUser ? "rounded-tl-sm bg-surface" : "rounded-tr-sm bg-accent/[0.06]",
          selected ? "border-accent ring-2 ring-accent/25" : "border-border hover:border-ink-faint/60",
        )}
      >
        <div className="mb-1 flex items-center gap-2 text-[11px] text-ink-faint">
          <span className="font-medium text-ink-muted">{isUser ? "Patient" : "Assistant"}</span>
          {added ? <span className="pill pill-accent" title={`Added by ${added.authorRaterId}: ${added.reason}`}>Added · {added.authorRaterId}</span> : <span className="tabular-nums">#{turn.index + 1}</span>}
          {turn.score !== null && <span title="The LLM judge's score for this message">judge {Math.round(turn.score * 100)}%</span>}
          <span className="ml-auto flex items-center gap-1.5">
            {edit?.changed && <EditedBadge edit={edit} target={target} />}
            {criteria.length > 0 && (
              <span className={clsx("pill", complete ? "pill-ok" : rated > 0 ? "pill-warn" : "pill-neutral")} title={`${rated} of ${criteria.length} criteria marked`}>
                {rated}/{criteria.length}
              </span>
            )}
          </span>
        </div>

        {editing ? (
          <div className="space-y-2" onClick={(e) => e.stopPropagation()} onKeyDown={(e) => e.key === "Escape" && setEditing(false)}>
            <textarea autoFocus value={draft} onChange={(e) => setDraft(e.target.value)} rows={Math.min(12, Math.max(3, draft.split("\n").length + 1))} className="field" />
            <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder={added ? "Why does this message belong? (required)" : "Why are you changing this message? (required)"} className="field" />
            {error && <p className="text-xs text-danger">{error}</p>}
            <div className="flex gap-2">
              <button disabled={busy} onClick={save} className="btn-primary h-8 px-3 text-xs">{busy && <Loader2 className="h-3 w-3 animate-spin" />} Save correction</button>
              <button onClick={() => setEditing(false)} className="btn-subtle h-8 px-3 text-xs">Cancel</button>
            </div>
          </div>
        ) : (
          <p className="whitespace-pre-wrap text-[15px] leading-relaxed text-ink">{turn.content}</p>
        )}

        {turn.attachments?.map((photo) => (
          <div key={photo.filename} className="mt-2 flex items-start gap-2 rounded-lg border border-border bg-surface-2 p-2 text-xs text-ink-muted">
            <Camera className="mt-0.5 h-4 w-4 shrink-0 text-ink-faint" />
            <div><b className="text-ink">Photo sent</b> · <span className="font-mono">{photo.filename}</span><div>“{photo.description}”</div></div>
          </div>
        ))}

        {!isUser && turn.tool_calls && turn.tool_calls.length > 0 && <DocumentChips calls={turn.tool_calls} patientId={patientId} known={known} />}
        {!isUser && isEngineer && turn.tool_calls && <EngineerTools calls={turn.tool_calls} />}
        <Attempts attempts={turn.attempts ?? []} kept={keptAttemptIndex(turn)} feedback={turn.judge_feedback ?? ""} />

        {canEdit && (!added || canChangeAdded) && !editing && selected && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              beginEdit();
            }}
            className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-ink-muted hover:text-accent"
          >
            <Pencil className="h-3 w-3" /> Edit message <kbd>e</kbd>
          </button>
        )}
        {added && !editing && selected && canChangeAdded && canEdit && (
          <button disabled={busy} onClick={(e) => { e.stopPropagation(); void remove(); }} className="ml-3 mt-2 inline-flex items-center gap-1 text-xs font-medium text-ink-muted hover:text-danger"><Trash2 className="h-3 w-3" /> Remove</button>
        )}
        {canEdit && !editing && selected && (
          <button onClick={(e) => { e.stopPropagation(); onAddAfter(); }} className="ml-3 mt-2 inline-flex items-center gap-1 text-xs font-medium text-ink-muted hover:text-accent" title="Write a message that follows this one">
            <MessageSquarePlus className="h-3 w-3" /> Add message after
          </button>
        )}
        {error && !editing && <p className="mt-1 text-xs text-danger">{error}</p>}
      </div>
    </div>
  );
}

export function SegmentDivider({ id, label, outcome, active, onOpen }: { id: string; label: string; outcome?: string; active: boolean; onOpen: () => void }) {
  return (
    <div id={`segment-${id}`} className="my-2 flex items-center gap-3">
      <div className="h-px flex-1 bg-border" />
      <button onClick={onOpen} className={clsx("pill gap-1.5 px-3 py-1", active ? "pill-accent" : "pill-neutral")} title="Show this segment's scenario">
        <History className="h-3 w-3" /> {id} · {label}
        {outcome && <span className="opacity-70">→ {outcome}</span>}
      </button>
      <div className="h-px flex-1 bg-border" />
    </div>
  );
}
