"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { LogOut, Wrench } from "lucide-react";
import { Avatar } from "./ui";
import type { Doctor } from "@/lib/types";

/** The signed-in reviewer, supplied by the root layout so it is correct on the first render. */
export function UserMenu({ doctor }: { doctor: Doctor | null }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);

  async function signOut() {
    await fetch("/api/auth/logout", { method: "POST" });
    router.push("/login");
    router.refresh();
  }

  async function toggleEngineerView() {
    if (!doctor) return;
    setBusy(true);
    await fetch("/api/profile", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ engineerView: !doctor.engineerView }),
    });
    setBusy(false);
    router.refresh();
  }

  if (!doctor) {
    return (
      <Link href="/login" className="btn-ghost h-9">
        Sign in
      </Link>
    );
  }

  const canSwitchView = doctor.role !== "engineer";
  return (
    <div className="flex items-center gap-1.5">
      {canSwitchView && (
        <button
          onClick={toggleEngineerView}
          disabled={busy}
          className={`btn-subtle h-9 w-9 p-0 ${doctor.engineerView ? "bg-tool/15 text-tool" : ""}`}
          title={doctor.engineerView ? "Engineering checks shown: tool_use criteria and tool arguments. Click to hide them" : "Show the engineering checks (tool_use criteria and tool arguments)"}
          aria-pressed={doctor.engineerView}
        >
          <Wrench className="h-4 w-4" />
        </button>
      )}
      <div className="hidden items-center gap-2 rounded-lg bg-surface-2 py-1 pl-1 pr-2.5 sm:flex">
        <Avatar name={doctor.fullName} className="h-7 w-7 text-[10px]" />
        <div className="leading-tight">
          <div className="text-[13px] font-medium text-ink">{doctor.fullName}</div>
          <div className="text-[10px] uppercase tracking-wide text-ink-faint">
            {doctor.role} · <span className="font-mono">{doctor.raterId}</span>
          </div>
        </div>
      </div>
      <button onClick={signOut} className="btn-subtle h-9 w-9 p-0" title="Sign out" aria-label="Sign out">
        <LogOut className="h-4 w-4" />
      </button>
    </div>
  );
}
