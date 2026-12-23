"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type ReactNode } from "react";
import clsx from "clsx";
import { History, Loader2, Pencil, Undo2 } from "lucide-react";
import { formatDateTime } from "@/lib/format";
import type { FieldEdit } from "@/lib/edit-overlay";
import type { EditEntityType } from "@/lib/store/rows";

export interface EditTarget {
  entityType: EditEntityType;
  entityKey: string;
  field: string;
}

export async function postEdit(target: EditTarget, value: string | number | boolean, reason: string): Promise<string | null> {
  const res = await fetch("/api/edits", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...target, value, reason }),
  });
  if (res.ok) return null;
  const data = (await res.json().catch(() => ({}))) as { error?: string };
  return data.error ?? "The edit could not be saved.";
}

/** Marker beside an edited value: who changed it, when, why and what it was, with a one-click restore. */
export function EditedBadge({ edit, target }: { edit: FieldEdit; target: EditTarget }) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);

  async function restore() {
    setBusy(true);
    await postEdit(target, edit.original as string | number, "Restored the original value.");
    setBusy(false);
    setOpen(false);
    router.refresh();
  }

  if (!edit.changed) return null;
  return (
    <span className="relative inline-block align-middle">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="pill pill-warn cursor-pointer gap-1"
        aria-expanded={open}
        title="Edited by a doctor; the original is kept"
      >
        <History className="h-3 w-3" /> edited
      </button>
      {open && (
        <span className="card absolute left-0 top-full z-20 mt-1 block w-72 p-3 text-left text-xs shadow-lift">
          <span className="label block">Original (kept)</span>
          <span className="mt-0.5 block whitespace-pre-wrap text-ink-muted line-through decoration-ink-faint">{String(edit.original)}</span>
          <span className="label mt-2 block">Now</span>
          <span className="mt-0.5 block whitespace-pre-wrap text-ink">{String(edit.current)}</span>
          <span className="mt-2 block text-ink-muted">
            <span className="font-mono">{edit.by}</span> · {formatDateTime(edit.at)}
            {edit.revisions > 1 && ` · ${edit.revisions} revisions`}
          </span>
          <span className="mt-1 block text-ink">“{edit.reason}”</span>
          <button type="button" onClick={restore} disabled={busy} className="btn-ghost mt-2 h-7 px-2 text-xs">
            {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : <Undo2 className="h-3 w-3" />} Restore original
          </button>
        </span>
      )}
    </span>
  );
}

interface EditableValueProps {
  target: EditTarget;
  value: string | number | null | undefined;
  edit?: FieldEdit;
  multiline?: boolean;
  /** Renders the value differently from its raw text (for example a badge); the editor still edits the raw value. */
  children?: ReactNode;
  className?: string;
  label?: string;
}

/** A value on an EMR record that a doctor can correct in place; the original is stored beside the correction. */
export function EditableValue({ target, value, edit, multiline, children, className, label }: EditableValueProps) {
  const router = useRouter();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const field = useRef<HTMLTextAreaElement | HTMLInputElement>(null);
  const isNumber = typeof value === "number";

  useEffect(() => {
    if (editing) field.current?.focus();
  }, [editing]);

  function begin() {
    setDraft(value === null || value === undefined ? "" : String(value));
    setReason("");
    setError(null);
    setEditing(true);
  }

  async function save() {
    const parsed = isNumber ? Number(draft) : draft;
    if (isNumber && (draft.trim() === "" || Number.isNaN(parsed))) return setError("Enter a number.");
    setSaving(true);
    const problem = await postEdit(target, parsed, reason);
    setSaving(false);
    if (problem) return setError(problem);
    setEditing(false);
    router.refresh();
  }

  function onKeyDown(event: React.KeyboardEvent) {
    if (event.key === "Escape") setEditing(false);
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) void save();
  }

  if (editing) {
    const editor = (
      <div className={clsx("card space-y-2 border-accent/40 p-3 shadow-lift", multiline ? "my-1" : "absolute left-0 top-full z-30 mt-1 w-72 max-w-[85vw] text-left font-normal normal-case tracking-normal")} onKeyDown={onKeyDown}>
        {label && <div className="label">{label}</div>}
        {multiline ? (
          <textarea ref={field as React.RefObject<HTMLTextAreaElement>} value={draft} onChange={(e) => setDraft(e.target.value)} rows={Math.min(14, Math.max(3, draft.split("\n").length + 1))} className="field" />
        ) : (
          <input ref={field as React.RefObject<HTMLInputElement>} value={draft} onChange={(e) => setDraft(e.target.value)} className="field" />
        )}
        <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why are you changing this? (required)" className="field" />
        {error && <p className="text-xs text-danger">{error}</p>}
        <div className="flex flex-wrap items-center gap-2">
          <button onClick={save} disabled={saving} className="btn-primary h-8 px-3 text-xs">
            {saving && <Loader2 className="h-3 w-3 animate-spin" />} Save correction
          </button>
          <button onClick={() => setEditing(false)} className="btn-subtle h-8 px-3 text-xs">
            Cancel
          </button>
          <span className="text-[11px] text-ink-faint sm:ml-auto">The original stays on record · ⌘↵ to save</span>
        </div>
      </div>
    );
    if (multiline) return editor;
    return (
      <span className="relative inline-block">
        {children ?? String(value ?? "—")}
        {editor}
      </span>
    );
  }

  return (
    <span className={clsx("group/edit relative inline", className)}>
      {children ?? <span className={multiline ? "whitespace-pre-wrap" : ""}>{value === null || value === undefined || value === "" ? "—" : String(value)}</span>}
      <button
        type="button"
        onClick={begin}
        className="ml-1 inline-flex h-5 w-5 translate-y-0.5 items-center justify-center rounded text-ink-faint opacity-0 transition hover:bg-surface-2 hover:text-accent focus-visible:opacity-100 group-hover/edit:opacity-100"
        aria-label={`Edit ${label ?? "value"}`}
        title="Correct this value"
      >
        <Pencil className="h-3 w-3" />
      </button>
      {edit && edit.changed && (
        <span className="ml-1">
          <EditedBadge edit={edit} target={target} />
        </span>
      )}
    </span>
  );
}
