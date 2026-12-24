"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import clsx from "clsx";
import { Bot, Loader2, User } from "lucide-react";
import { MAX_ADDED_TURN_LENGTH } from "@/lib/added-turns";

interface Props {
  sessionKey: string;
  afterTurnIndex: number;
  /** The role of the message it follows; the new one starts as the other side's reply. */
  followsRole: "user" | "assistant";
  onDone: () => void;
}

const ROLES = [
  { role: "user", label: "Patient", icon: User },
  { role: "assistant", label: "Assistant", icon: Bot },
] as const;

/** Writes a message of the doctor's own into the chat, after the selected one. */
export function AddMessageForm({ sessionKey, afterTurnIndex, followsRole, onDone }: Props) {
  const router = useRouter();
  const [role, setRole] = useState<"user" | "assistant">(followsRole === "user" ? "assistant" : "user");
  const [content, setContent] = useState("");
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function save() {
    setBusy(true);
    const res = await fetch(`/api/chats/${sessionKey}/turns`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ afterTurnIndex, role, content, reason }),
    });
    setBusy(false);
    if (!res.ok) return setError(((await res.json().catch(() => ({}))) as { error?: string }).error ?? "The message could not be saved.");
    onDone();
    router.refresh();
  }

  return (
    <div className="card mx-auto w-full max-w-[88%] space-y-2 border-accent/40 p-3" onKeyDown={(e) => e.key === "Escape" && onDone()}>
      <div className="flex items-center gap-2">
        <span className="text-xs font-semibold text-ink">Add a message after this one, as the</span>
        <div className="flex gap-1" role="radiogroup" aria-label="Who writes it">
          {ROLES.map(({ role: value, label, icon: Icon }) => (
            <button key={value} type="button" role="radio" aria-checked={role === value} onClick={() => setRole(value)} className={clsx("inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs", role === value ? "border-accent bg-accent/10 text-ink" : "border-border text-ink-muted hover:bg-surface-2")}>
              <Icon className="h-3 w-3" /> {label}
            </button>
          ))}
        </div>
      </div>
      <textarea autoFocus value={content} onChange={(e) => setContent(e.target.value)} rows={4} maxLength={MAX_ADDED_TURN_LENGTH} placeholder={role === "user" ? "What the patient says" : "What the assistant should have said"} className="field" />
      <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why does the chat need this message? (required)" className="field" />
      {error && <p className="text-xs text-danger">{error}</p>}
      <div className="flex gap-2">
        <button disabled={busy} onClick={save} className="btn-primary h-8 px-3 text-xs">{busy && <Loader2 className="h-3 w-3 animate-spin" />} Add message</button>
        <button onClick={onDone} className="btn-subtle h-8 px-3 text-xs">Cancel</button>
        <span className="ml-auto self-center text-[11px] text-ink-faint">Saved beside the chat, tagged as yours; the original is untouched.</span>
      </div>
    </div>
  );
}
