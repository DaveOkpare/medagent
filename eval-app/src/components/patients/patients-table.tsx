"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import { Avatar, Pill, ProgressBar } from "@/components/ui";

export interface PatientRowView {
  id: string;
  name: string;
  age: number | null;
  sex: string | null;
  nationality: string | null;
  tier: string | null;
  encounters: number;
  chats: number;
  validated: number;
  flagged: number;
}

export function PatientsTable({ rows }: { rows: PatientRowView[] }) {
  const [query, setQuery] = useState("");
  const [onlyChats, setOnlyChats] = useState(false);
  const shown = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    return rows.filter((row) => (!onlyChats || row.chats > 0) && words.every((w) => `${row.name} ${row.id} ${row.nationality} ${row.tier}`.toLowerCase().includes(w)));
  }, [rows, query, onlyChats]);

  return (
    <>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <div className="relative max-w-sm flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-faint" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search by name, id, country…" className="field pl-9" autoFocus />
        </div>
        <label className="flex items-center gap-2 text-sm text-ink-muted">
          <input type="checkbox" checked={onlyChats} onChange={(e) => setOnlyChats(e.target.checked)} className="h-4 w-4 accent-[rgb(var(--accent))]" />
          With a chat to review
        </label>
        <span className="text-xs text-ink-faint">{shown.length} of {rows.length}</span>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {shown.map((row) => (
          <Link key={row.id} href={`/patients/${row.id}`} className="card group p-4 transition hover:border-accent/50 hover:shadow-lift">
            <div className="flex items-center gap-3">
              <Avatar name={row.name} className="h-10 w-10 text-sm" />
              <div className="min-w-0">
                <div className="truncate font-semibold text-ink group-hover:text-accent">{row.name}</div>
                <div className="text-xs text-ink-muted">{row.id} · {row.age ?? "?"} y · {row.sex} · {row.nationality}</div>
              </div>
            </div>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {row.tier && <Pill>{row.tier.split(":")[0]}</Pill>}
              <Pill tone="accent">{row.encounters} encounters</Pill>
              {row.chats > 0 && <Pill tone="ai">{row.chats} chat{row.chats > 1 ? "s" : ""}</Pill>}
              {row.flagged > 0 && <Pill tone="danger">{row.flagged} flagged</Pill>}
            </div>
            <div className="mt-3">
              <div className="mb-1 flex justify-between text-[11px] text-ink-muted"><span>EMR validated</span><span className="tabular-nums">{row.validated}/{row.encounters}</span></div>
              <ProgressBar value={row.validated} max={row.encounters} tone="ok" label="Encounters validated" />
            </div>
          </Link>
        ))}
      </div>
    </>
  );
}
