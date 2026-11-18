"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import clsx from "clsx";
import { ArrowRight, Search } from "lucide-react";
import type { QueueItem } from "@/lib/types";
import { StatusBadge } from "./status-badge";

type QueueTab = "active" | "finished";

const TABS: { key: QueueTab; label: string }[] = [
  { key: "active", label: "To review" },
  { key: "finished", label: "Finished" },
];

function tabOf(item: QueueItem): QueueTab {
  return item.raterStatus === "submitted" ? "finished" : "active";
}

export function QueueClient({ items }: { items: QueueItem[] }) {
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState<QueueTab>("active");

  const counts = useMemo(() => {
    const c = { active: 0, finished: 0 };
    for (const i of items) c[tabOf(i)]++;
    return c;
  }, [items]);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return items.filter((i) => {
      if (tabOf(i) !== tab) return false;
      if (!q) return true;
      return (
        i.patientName.toLowerCase().includes(q) ||
        i.mrnNo.toLowerCase().includes(q) ||
        i.sessionId.toLowerCase().includes(q) ||
        i.topics.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [items, query, tab]);

  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative w-full sm:max-w-xs">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-faint" />
          <input
            className="field pl-9"
            placeholder="Search patient, MRN, or topic…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="flex items-center gap-1 rounded-lg border border-border bg-surface p-1">
          {TABS.map((t) => (
            <button
              key={t.key}
              onClick={() => setTab(t.key)}
              aria-pressed={tab === t.key}
              className={clsx(
                "rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                tab === t.key ? "bg-surface-2 text-ink" : "text-ink-muted hover:text-ink",
              )}
            >
              {t.label}
              <span className="ml-1.5 text-xs text-ink-faint">{counts[t.key]}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-hidden card">
        {visible.length === 0 ? (
          <div className="p-10 text-center text-sm text-ink-muted">
            {items.length === 0 ? "No sessions assigned to you yet." : "No sessions match."}
          </div>
        ) : (
          <ul className="divide-y divide-border">
            {visible.map((i) => (
              <li key={i.sessionId}>
                <Link
                  href={`/review/${i.sessionId}`}
                  className="group flex items-center gap-4 px-5 py-4 transition-colors hover:bg-surface-2"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-medium text-ink">{i.patientName}</span>
                      <span className="chip">{i.mrnNo}</span>
                      <span className="text-xs text-ink-faint">
                        {i.patientAge < 2 ? `${Math.round(i.patientAge * 12)} mo` : `${i.patientAge}y`} · {i.patientSex}
                        {i.language ? ` · ${i.language}` : ""}
                      </span>
                      {i.isEval && (
                        <span
                          className="chip border-warn/30 bg-warn/10 text-warn"
                          title="Selected for the hard benchmark set (sampling/select_benchmark_sessions.py)"
                        >
                          Eval
                        </span>
                      )}
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                      {i.topics.map((t) => (
                        <span key={t} className="chip border-accent/20 bg-accent/5 text-accent">
                          {t}
                        </span>
                      ))}
                      <span className="text-xs text-ink-faint">
                        · {i.turnCount} turns · {i.ratedCount}/{i.criteriaCount} criteria rated
                      </span>
                    </div>
                  </div>
                  <StatusBadge status={i.raterStatus} />
                  <ArrowRight className="h-4 w-4 text-ink-faint transition-transform group-hover:translate-x-0.5 group-hover:text-ink" />
                </Link>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
