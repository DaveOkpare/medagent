"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import clsx from "clsx";
import { Stethoscope } from "lucide-react";
import { ThemeToggle } from "./theme-toggle";
import type { Doctor } from "@/lib/types";
import { UserMenu } from "./user-menu";

const LINKS = [
  { href: "/", label: "Queue" },
  { href: "/contributors", label: "Contributors" },
  { href: "/about", label: "About" },
  { href: "/how-to", label: "How to use" },
];

const ADMIN_LINKS = [
  { href: "/admin", label: "Admin" },
  { href: "/agreement", label: "Agreement" },
];

export function TopNav({ doctor }: { doctor: Doctor | null }) {
  const pathname = usePathname();
  const links = doctor?.isAdmin ? [...LINKS.slice(0, 2), ...ADMIN_LINKS, ...LINKS.slice(2)] : LINKS;

  // The review workspace is full-bleed; keep the chrome minimal but present.
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-surface/80 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1600px] items-center gap-6 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold text-ink">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent/10 text-accent">
            <Stethoscope className="h-4.5 w-4.5" strokeWidth={2} />
          </span>
          <span className="hidden sm:inline">MedAgent Review</span>
        </Link>

        <nav className="flex items-center gap-1">
          {links.map((l) => {
            const active = l.href === "/" ? pathname === "/" : pathname.startsWith(l.href);
            return (
              <Link
                key={l.href}
                href={l.href}
                className={clsx(
                  "rounded-lg px-3 py-1.5 text-sm font-medium transition-colors",
                  active ? "bg-surface-2 text-ink" : "text-ink-muted hover:text-ink",
                )}
              >
                {l.label}
              </Link>
            );
          })}
        </nav>

        <div className="ml-auto flex items-center gap-2">
          <ThemeToggle />
          <UserMenu doctor={doctor} />
        </div>
      </div>
    </header>
  );
}
