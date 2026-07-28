"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LogOut, UserRound } from "lucide-react";
import type { Doctor } from "@/lib/types";

export function UserMenu() {
  const [doctor, setDoctor] = useState<Doctor | null>(null);
  const [loaded, setLoaded] = useState(false);
  const router = useRouter();

  useEffect(() => {
    fetch("/api/auth/me")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setDoctor(d?.doctor ?? null))
      .catch(() => setDoctor(null))
      .finally(() => setLoaded(true));
  }, []);

  async function signOut() {
    await fetch("/api/auth/logout", { method: "POST" });
    setDoctor(null);
    router.push("/login");
    router.refresh();
  }

  if (!loaded) return <div className="h-9 w-9" />;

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
      </div>
      <button onClick={signOut} className="btn-subtle h-9 w-9 p-0" title="Sign out" aria-label="Sign out">
        <LogOut className="h-4 w-4" />
      </button>
    </div>
  );
}
