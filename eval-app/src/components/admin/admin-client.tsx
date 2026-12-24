"use client";

import { useRouter } from "next/navigation";
import { useState, useTransition } from "react";
import { Download, Shuffle, UploadCloud, UserMinus, UserPlus } from "lucide-react";
import Link from "next/link";
import { Pill } from "@/components/ui";
import type { AdminSessionRow, RaterAccount, RaterStatus } from "@/lib/assignment-service";
import { ROLES, type Role } from "@/lib/types";

const STATUS_TONE: Record<RaterStatus, "neutral" | "warn" | "ok"> = { not_started: "neutral", in_progress: "warn", submitted: "ok" };
const STATUS_TEXT: Record<RaterStatus, string> = { not_started: "not started", in_progress: "in progress", submitted: "submitted" };

async function call(url: string, method: string, body?: unknown): Promise<{ ok: boolean; data: Record<string, unknown> }> {
  const res = await fetch(url, { method, headers: { "content-type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
  const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
  return { ok: res.ok, data };
}

const EXPORTS = [
  { href: "/api/export?format=csv", label: "All ratings (CSV)" },
  { href: "/api/export?format=scores", label: "Scores per rater (CSV)" },
  { href: "/api/export?format=json", label: "All ratings (JSON)" },
  { href: "/api/export?format=contributions", label: "Doctors' additions and corrections (CSV)" },
];

export function AdminClient({ sessions, raters }: { sessions: AdminSessionRow[]; raters: RaterAccount[] }) {
  const router = useRouter();
  const [message, setMessage] = useState<string | null>(null);
  const [pending, startTransition] = useTransition();
  const assignable = raters.filter((r) => !r.isAdmin);

  const run = (action: () => Promise<{ ok: boolean; data: Record<string, unknown> }>, success: (data: Record<string, unknown>) => string) =>
    startTransition(async () => {
      const { ok, data } = await action();
      setMessage(ok ? success(data) : String(data.error ?? "That did not work."));
      router.refresh();
    });

  return (
    <div className="space-y-8">
      <section className="card flex flex-wrap items-center gap-3 p-4">
        <button type="button" disabled={pending} className="btn-primary" onClick={() => run(() => call("/api/admin/assignments/auto", "POST"), (d) => `Created ${d.created} assignments.`)}>
          <Shuffle className="h-4 w-4" /> Auto-assign two raters per chat
        </button>
        <button type="button" disabled={pending} className="btn-ghost" onClick={() => run(() => call("/api/import", "POST"), (d) => `Imported ${d.patients} patients, ${d.encounters} encounters, ${d.conversations} conversations.`)}>
          <UploadCloud className="h-4 w-4" /> Re-import corpus
        </button>
        <span className="ml-auto flex flex-wrap gap-2">
          {EXPORTS.map((e) => <a key={e.href} href={e.href} className="btn-ghost"><Download className="h-4 w-4" />{e.label}</a>)}
        </span>
        {message && <p role="status" className="w-full text-sm text-ink-muted">{message}</p>}
      </section>

      <section>
        <h2 className="mb-3 text-lg font-semibold">Conversations</h2>
        <div className="card divide-y divide-border">
          {sessions.length === 0 && <p className="p-4 text-sm text-ink-muted">No conversations imported yet. Use Re-import corpus.</p>}
          {sessions.map((session) => (
            <div key={session.sessionKey} className="flex flex-wrap items-center gap-3 p-3 text-sm">
              <div className="min-w-[200px] flex-1">
                <Link href={`/chats/${session.sessionKey}`} className="font-medium text-ink hover:underline">{session.patientName}</Link>
                <span className="ml-2 text-ink-faint">{session.sessionKey.split("_")[1]}</span>
                {session.isFixture && <span className="ml-2"><Pill tone="warn">Sample</Pill></span>}
                <span className="ml-2"><Pill tone={session.cohort === "eval" ? "accent" : "neutral"}>{session.cohort === "eval" ? "Eval" : "Train"}</Pill></span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {session.assignees.map((a) => (
                  <span key={a.userId} className="inline-flex items-center gap-1">
                    <Pill tone={STATUS_TONE[a.status]}>{a.raterId} · {STATUS_TEXT[a.status]}</Pill>
                    {a.status === "not_started" && (
                      <button type="button" className="btn-icon h-6 w-6" aria-label={`Unassign ${a.raterId}`} onClick={() => run(() => call("/api/admin/assignments", "DELETE", { sessionKey: session.sessionKey, userId: a.userId }), () => `Unassigned ${a.raterId}.`)}><UserMinus className="h-3.5 w-3.5" /></button>
                    )}
                  </span>
                ))}
                {session.doctorCount < 2 && (
                  <label className="inline-flex items-center gap-1 text-xs text-ink-muted">
                    <UserPlus className="h-3.5 w-3.5" />
                    <select
                      className="field w-auto py-1 text-xs"
                      aria-label={`Assign a rater to ${session.sessionKey}`}
                      value=""
                      onChange={(e) => e.target.value && run(() => call("/api/admin/assignments", "POST", { sessionKey: session.sessionKey, userId: e.target.value }), () => "Assigned.")}
                    >
                      <option value="">Assign…</option>
                      {assignable.filter((r) => !session.assignees.some((a) => a.userId === r.userId)).map((r) => <option key={r.userId} value={r.userId}>{r.raterId} · {r.fullName}</option>)}
                    </select>
                  </label>
                )}
                {session.isDoubleRated && <Link href={`/admin/compare/${session.sessionKey}`} className="btn-ghost py-1 text-xs">Compare</Link>}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2 className="mb-3 text-lg font-semibold">Accounts</h2>
        <div className="card divide-y divide-border">
          {raters.map((rater) => (
            <div key={rater.userId} className="flex items-center gap-3 p-3 text-sm">
              <span className="w-14 font-mono text-xs text-ink-faint">{rater.raterId}</span>
              <span className="flex-1 font-medium">{rater.fullName}</span>
              <span className="text-xs text-ink-muted">{rater.assignedCount} chats</span>
              <select
                className="field w-auto py-1 text-xs"
                aria-label={`Role of ${rater.fullName}`}
                value={rater.role}
                onChange={(e) => run(() => call("/api/admin/users", "PATCH", { userId: rater.userId, role: e.target.value as Role }), () => "Role updated.")}
              >
                {ROLES.map((role) => <option key={role} value={role}>{role}</option>)}
              </select>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
