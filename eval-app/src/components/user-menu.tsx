"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { LogOut, UserRound } from "lucide-react";
import type { Doctor } from "@/lib/types";

/** The signed-in reviewer, supplied by the root layout so it is correct on the
 * first render and refreshes with `router.refresh()` after sign-in or out. */
export function UserMenu({ doctor }: { doctor: Doctor | null }) {
  const router = useRouter();

  async function signOut() {
    await fetch("/api/auth/logout", { method: "POST" });
    router.push("/login");
    router.refresh();
  }

  if (!doctor) {
    return (
      <Link href="/login" className="btn-ghost h-9">
        Sign in
      </Link>
    );
  }

  return (
    <div className="flex items-center gap-2">
      <div className="hidden items-center gap-2 rounded-lg bg-surface-2 px-2.5 py-1.5 sm:flex">
        <UserRound className="h-4 w-4 text-ink-muted" />
        <span className="text-sm font-medium text-ink">{doctor.fullName}</span>
        <span className="chip py-0 font-mono text-[10px]" title="Your rater id, stored on every rating you make">
          {doctor.raterId}
        </span>
      </div>
      <button onClick={signOut} className="btn-subtle h-9 w-9 p-0" title="Sign out" aria-label="Sign out">
        <LogOut className="h-4 w-4" />
      </button>
    </div>
  );
}
