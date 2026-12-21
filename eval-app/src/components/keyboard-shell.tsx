"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, Search, User, X } from "lucide-react";
import type { SearchEntry } from "@/lib/search";
import { GO_SHORTCUTS, SHORTCUT_GROUPS } from "@/lib/shortcuts";

const OPEN_PALETTE = "medagent:palette";
const OPEN_HELP = "medagent:help";
const SEQUENCE_WINDOW_MS = 900;

export function openCommandPalette(): void {
  window.dispatchEvent(new Event(OPEN_PALETTE));
}

export function openShortcutHelp(): void {
  window.dispatchEvent(new Event(OPEN_HELP));
}

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName);
}

function useDebounced<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}

function Palette({ onClose }: { onClose: () => void }) {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchEntry[]>([]);
  const [active, setActive] = useState(0);
  const debounced = useDebounced(query, 120);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/search?q=${encodeURIComponent(debounced)}`)
      .then((res) => (res.ok ? res.json() : { results: [] }))
      .then((data: { results: SearchEntry[] }) => {
        if (cancelled) return;
        const pages: SearchEntry[] = Object.values(GO_SHORTCUTS)
          .filter((go) => debounced === "" || go.label.toLowerCase().includes(debounced.toLowerCase()))
          .map((go) => ({ kind: "page", title: go.label, subtitle: "Page", href: go.href, haystack: go.label }));
        setResults([...data.results, ...pages].slice(0, 14));
        setActive(0);
      });
    return () => {
      cancelled = true;
    };
  }, [debounced]);

  function go(entry: SearchEntry | undefined) {
    if (!entry) return;
    onClose();
    router.push(entry.href);
  }

  function onKeyDown(event: React.KeyboardEvent) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActive((n) => Math.min(n + 1, results.length - 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive((n) => Math.max(n - 1, 0));
    } else if (event.key === "Enter") go(results[active]);
  }

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-black/40 p-4 pt-[12vh]" onMouseDown={onClose}>
      <div role="dialog" aria-label="Search" className="card w-full max-w-xl overflow-hidden shadow-lift" onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-2 border-b border-border px-3">
          <Search className="h-4 w-4 text-ink-faint" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Search a patient, a chat or a page…"
            className="h-12 flex-1 bg-transparent text-sm text-ink outline-none placeholder:text-ink-faint"
          />
          <kbd>esc</kbd>
        </div>
        <ul className="max-h-[50vh] overflow-y-auto p-1.5">
          {results.length === 0 && <li className="px-3 py-6 text-center text-sm text-ink-muted">Nothing matches.</li>}
          {results.map((entry, position) => (
            <li key={`${entry.href}-${position}`}>
              <button
                onMouseEnter={() => setActive(position)}
                onClick={() => go(entry)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left ${position === active ? "bg-accent/10" : ""}`}
              >
                {entry.kind === "patient" ? <User className="h-4 w-4 text-ink-faint" /> : <FileText className="h-4 w-4 text-ink-faint" />}
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium text-ink">{entry.title}</span>
                  <span className="block truncate text-xs text-ink-muted">{entry.subtitle}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function ShortcutHelp({ onClose }: { onClose: () => void }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onMouseDown={onClose}>
      <div role="dialog" aria-label="Keyboard shortcuts" className="card max-h-[85vh] w-full max-w-2xl overflow-y-auto p-6 shadow-lift" onMouseDown={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-semibold text-ink">Keyboard shortcuts</h2>
          <button onClick={onClose} className="btn-subtle h-8 w-8 p-0" aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="grid gap-6 sm:grid-cols-2">
          {SHORTCUT_GROUPS.map((group) => (
            <section key={group.title}>
              <h3 className="label mb-2">{group.title}</h3>
              <dl className="space-y-1.5">
                {group.rows.map(([keys, what]) => (
                  <div key={keys + what} className="flex items-baseline justify-between gap-3 text-sm">
                    <dt className="font-mono text-xs text-ink-muted">{keys}</dt>
                    <dd className="text-right text-ink">{what}</dd>
                  </div>
                ))}
              </dl>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}

/** Global shortcuts (search, go-to, help) and their dialogs; mounted once in the layout for signed-in users. */
export function KeyboardShell() {
  const router = useRouter();
  const [dialog, setDialog] = useState<"palette" | "help" | null>(null);
  const pendingGo = useRef<number | null>(null);

  const close = useCallback(() => setDialog(null), []);

  useEffect(() => {
    const openPalette = () => setDialog("palette");
    const openHelp = () => setDialog("help");
    window.addEventListener(OPEN_PALETTE, openPalette);
    window.addEventListener(OPEN_HELP, openHelp);
    return () => {
      window.removeEventListener(OPEN_PALETTE, openPalette);
      window.removeEventListener(OPEN_HELP, openHelp);
    };
  }, []);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") return setDialog(null);
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        return setDialog((current) => (current === "palette" ? null : "palette"));
      }
      if (event.metaKey || event.ctrlKey || event.altKey || isTyping(event.target)) return;
      if (event.key === "/") {
        event.preventDefault();
        return setDialog("palette");
      }
      if (event.key === "?") return setDialog("help");
      if (pendingGo.current !== null) {
        window.clearTimeout(pendingGo.current);
        pendingGo.current = null;
        const target = GO_SHORTCUTS[event.key.toLowerCase()];
        if (target) router.push(target.href);
        return;
      }
      if (event.key === "g") {
        pendingGo.current = window.setTimeout(() => (pendingGo.current = null), SEQUENCE_WINDOW_MS);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [router]);

  if (dialog === "palette") return <Palette onClose={close} />;
  if (dialog === "help") return <ShortcutHelp onClose={close} />;
  return null;
}
