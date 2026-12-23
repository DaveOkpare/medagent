"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import clsx from "clsx";
import { CircleHelp, Search, Stethoscope } from "lucide-react";
import { ThemeToggle } from "./theme-toggle";
import { UserMenu } from "./user-menu";
import { openCommandPalette, openShortcutHelp } from "./keyboard-shell";
import type { Doctor } from "@/lib/types";

const LINKS = [
  { href: "/", label: "Home" },
  { href: "/patients", label: "Patients" },
  { href: "/chats", label: "Chats" },
  { href: "/labs", label: "Labs" },
  { href: "/imaging", label: "Imaging" },
  { href: "/prescriptions", label: "Prescriptions" },
  { href: "/map", label: "Map" },
];

const ADMIN_LINKS = [
  { href: "/admin", label: "Admin" },
  { href: "/agreement", label: "Agreement" },
  { href: "/contributors", label: "Contributors" },
];

function isActive(pathname: string, href: string): boolean {
  if (href === "/") return pathname === "/";
  if (href === "/map") return pathname === "/map" || pathname.endsWith("/map");
  return pathname.startsWith(href);
}

export function TopNav({ doctor }: { doctor: Doctor | null }) {
  const pathname = usePathname();
  const signedIn = doctor !== null;
  const links = signedIn ? [...LINKS, ...(doctor.isAdmin ? ADMIN_LINKS : [])] : [];

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-surface/85 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1700px] items-center gap-4 px-4 sm:px-6">
        <Link href="/" className="flex shrink-0 items-center gap-2 font-semibold text-ink">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-brand text-white shadow-card">
            <Stethoscope className="h-[18px] w-[18px]" strokeWidth={2} />
          </span>
          <span className="hidden 2xl:inline">MedAgent Validate</span>
        </Link>

        <nav className="flex min-w-0 items-center gap-0.5 overflow-x-auto">
          {links.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className={clsx(
                "rounded-lg px-2.5 py-1.5 text-sm font-medium transition-colors",
                isActive(pathname, link.href) ? "bg-accent/12 text-accent" : "text-ink-muted hover:bg-surface-2 hover:text-ink",
              )}
            >
              {link.label}
            </Link>
          ))}
        </nav>

        <div className="ml-auto flex shrink-0 items-center gap-1.5">
          {signedIn && (
            <button onClick={openCommandPalette} className="btn-ghost hidden h-9 gap-2 px-2.5 text-ink-muted md:inline-flex" aria-label="Search">
              <Search className="h-4 w-4" />
              <span className="hidden text-xs 2xl:inline">Search</span>
              <kbd>⌘K</kbd>
            </button>
          )}
          <Link href="/how-to" title="How to validate" className={clsx("btn-subtle h-9 px-2.5", pathname.startsWith("/how-to") && "bg-surface-2 text-ink")}>
            <CircleHelp className="h-4 w-4" />
            <span className="hidden 2xl:inline">How to validate</span>
          </Link>
          {signedIn && (
            <button onClick={openShortcutHelp} className="btn-subtle hidden h-9 w-9 p-0 sm:inline-flex" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts">
              <kbd className="text-xs">?</kbd>
            </button>
          )}
          <ThemeToggle />
          <UserMenu doctor={doctor} />
        </div>
      </div>
    </header>
  );
}
