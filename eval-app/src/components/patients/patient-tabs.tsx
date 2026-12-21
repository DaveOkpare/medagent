"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import clsx from "clsx";

export interface PatientTab {
  segment: string;
  label: string;
  count?: number;
}

/** Tabs of the patient workspace; the active one follows the URL. */
export function PatientTabs({ patientId, tabs }: { patientId: string; tabs: PatientTab[] }) {
  const pathname = usePathname();
  const base = `/patients/${patientId}`;
  return (
    <nav className="mb-5 flex gap-1 overflow-x-auto border-b border-border" aria-label="Patient sections">
      {tabs.map((tab) => {
        const href = tab.segment ? `${base}/${tab.segment}` : base;
        const active = tab.segment ? pathname.startsWith(href) : pathname === base || pathname.startsWith(`${base}/encounters`);
        return (
          <Link key={tab.label} href={href} className={clsx("tab", active && "tab-active")}>
            {tab.label}
            {tab.count !== undefined && <span className="rounded-full bg-surface-2 px-1.5 text-[11px] tabular-nums text-ink-muted">{tab.count}</span>}
          </Link>
        );
      })}
    </nav>
  );
}
