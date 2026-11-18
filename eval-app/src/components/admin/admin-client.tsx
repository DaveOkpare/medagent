"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Download, GitCompare, Loader2, Shuffle, UserMinus, UserPlus } from "lucide-react";
import type { AdminSessionRow, AssigneeSummary, RaterAccount } from "@/lib/types";
import { REQUIRED_RATERS_PER_SESSION } from "@/lib/assignment";
import { StatusBadge } from "../status-badge";

const EXPORT_LINKS = [
  { href: "/api/export?format=csv", label: "Ratings CSV" },
  { href: "/api/export?format=json", label: "Ratings JSON" },
  { href: "/api/export?format=scores", label: "Scores CSV" },
];

async function callApi(url: string, method: string, body?: unknown): Promise<{ ok: boolean; data: Record<string, unknown> }> {
  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return { ok: res.ok, data: await res.json().catch(() => ({})) };
}

function AssigneeCell({
  assignee,
  sessionId,
  onRemove,
}: {
  assignee: AssigneeSummary;
  sessionId: string;
  onRemove: (sessionId: string, userId: string) => void;
}) {
  const canRemove = assignee.status === "not_started";
  return (
    <div className="flex items-center gap-2">
      <span className="chip py-0 font-mono text-[10px]">{assignee.raterId}</span>
      <span className="truncate text-sm text-ink">{assignee.fullName}</span>
      <StatusBadge status={assignee.status} />
      {canRemove && (
        <button
          onClick={() => onRemove(sessionId, assignee.userId)}
          className="btn-subtle h-6 w-6 p-0"
          title="Unassign"
          aria-label={`Unassign ${assignee.raterId} from ${sessionId}`}
        >
          <UserMinus className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  );
}

function AssignControl({
  sessionId,
  candidates,
  onAssign,
}: {
  sessionId: string;
  candidates: RaterAccount[];
  onAssign: (sessionId: string, userId: string) => void;
}) {
  const [userId, setUserId] = useState("");
  return (
    <div className="flex items-center gap-1.5">
      <select
        className="field h-8 w-44 py-1 text-xs"
        value={userId}
        onChange={(e) => setUserId(e.target.value)}
        aria-label={`Rater to assign to ${sessionId}`}
      >
        <option value="">Assign a rater…</option>
        {candidates.map((r) => (
          <option key={r.userId} value={r.userId}>
            {r.raterId} · {r.fullName}
          </option>
        ))}
      </select>
      <button
        className="btn-ghost h-8 px-2"
        disabled={!userId}
        onClick={() => {
          onAssign(sessionId, userId);
          setUserId("");
        }}
        title="Assign"
        aria-label={`Assign to ${sessionId}`}
      >
        <UserPlus className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

export function AdminClient({ sessions, raters }: { sessions: AdminSessionRow[]; raters: RaterAccount[] }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; isError: boolean } | null>(null);

  async function run(action: () => Promise<{ ok: boolean; data: Record<string, unknown> }>, success?: (data: Record<string, unknown>) => string) {
    setBusy(true);
    setMessage(null);
    try {
      const { ok, data } = await action();
      if (ok) setMessage(success ? { text: success(data), isError: false } : null);
      else setMessage({ text: String(data.error ?? "Request failed."), isError: true });
      router.refresh();
    } catch {
      setMessage({ text: "Network error.", isError: true });
    } finally {
      setBusy(false);
    }
  }

  const autoAssign = () =>
    run(
      () => callApi("/api/admin/assignments/auto", "POST"),
      (data) => {
        const shortfalls = (data.shortfalls as unknown[]).length;
        const created = `${data.created} assignment${data.created === 1 ? "" : "s"} created.`;
        return shortfalls > 0 ? `${created} ${shortfalls} session(s) still need more raters (register more non-admin accounts).` : created;
      },
    );
  const assign = (sessionId: string, userId: string) => run(() => callApi("/api/admin/assignments", "POST", { sessionId, userId }));
  const unassign = (sessionId: string, userId: string) => run(() => callApi("/api/admin/assignments", "DELETE", { sessionId, userId }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2">
        <button className="btn-primary" onClick={autoAssign} disabled={busy}>
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Shuffle className="h-4 w-4" />}
          Auto-assign (balanced)
        </button>
        <Link href="/agreement" className="btn-ghost">
          <GitCompare className="h-4 w-4" /> Agreement
        </Link>
        <span className="ml-auto flex flex-wrap items-center gap-2">
          {EXPORT_LINKS.map((l) => (
            <a key={l.href} href={l.href} download className="btn-ghost">
              <Download className="h-4 w-4" /> {l.label}
            </a>
          ))}
        </span>
      </div>

      {message && (
        <p className={message.isError ? "rounded-lg bg-danger/10 px-3 py-2 text-sm text-danger" : "rounded-lg bg-ok/10 px-3 py-2 text-sm text-ok"}>
          {message.text}
        </p>
      )}

      <section className="card overflow-hidden">
        <div className="border-b border-border px-5 py-3">
          <h2 className="font-semibold text-ink">Sessions</h2>
          <p className="text-xs text-ink-faint">
            Each session needs exactly {REQUIRED_RATERS_PER_SESSION} independent raters. Only a rater who has not started can be unassigned.
          </p>
        </div>
        <ul className="divide-y divide-border">
          {sessions.map((s) => {
            const taken = new Set(s.assignees.map((a) => a.userId));
            const candidates = raters.filter((r) => !taken.has(r.userId));
            const slotsOpen = REQUIRED_RATERS_PER_SESSION - s.assignees.length;
            return (
              <li key={s.sessionId} className="grid gap-3 px-5 py-4 lg:grid-cols-[200px_1fr_auto] lg:items-center">
                <div>
                  <p className="font-medium text-ink">{s.sessionId}</p>
                  <p className="text-xs text-ink-faint">
                    {s.patientName} · {s.mrnNo} · {s.criteriaCount} criteria
                  </p>
                </div>
                <div className="space-y-1.5">
                  {s.assignees.map((a) => (
                    <AssigneeCell key={a.userId} assignee={a} sessionId={s.sessionId} onRemove={unassign} />
                  ))}
                  {slotsOpen > 0 && <AssignControl sessionId={s.sessionId} candidates={candidates} onAssign={assign} />}
                </div>
                <div className="text-sm">
                  {s.isDoubleRated ? (
                    <Link href={`/admin/compare/${s.sessionId}`} className="btn-ghost h-8">
                      <GitCompare className="h-3.5 w-3.5" /> Compare
                    </Link>
                  ) : (
                    <span className="text-xs text-ink-faint">
                      {s.assignees.filter((a) => a.status === "submitted").length}/{REQUIRED_RATERS_PER_SESSION} submitted
                    </span>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      </section>

      <section className="card overflow-hidden">
        <div className="border-b border-border px-5 py-3">
          <h2 className="font-semibold text-ink">Raters</h2>
          <p className="text-xs text-ink-faint">Auto-assign draws on non-admin accounts; assign an admin by hand if needed.</p>
        </div>
        <ul className="divide-y divide-border">
          {raters.map((r) => (
            <li key={r.userId} className="flex items-center gap-3 px-5 py-2.5 text-sm">
              <span className="chip py-0 font-mono text-[10px]">{r.raterId}</span>
              <span className="text-ink">{r.fullName}</span>
              {r.isAdmin && <span className="chip py-0 text-[10px]">admin</span>}
              <span className="ml-auto text-xs text-ink-faint">{r.assignedCount} assigned</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
