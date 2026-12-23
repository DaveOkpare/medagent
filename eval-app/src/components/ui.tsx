import Link from "next/link";
import clsx from "clsx";
import { ChevronRight } from "lucide-react";
import type { ReactNode } from "react";
import type { Tone } from "@/lib/format";

export function Pill({ tone = "neutral", children, title }: { tone?: Tone; children: ReactNode; title?: string }) {
  return (
    <span className={clsx("pill", `pill-${tone}`)} title={title}>
      {children}
    </span>
  );
}

export interface Crumb {
  label: string;
  href?: string;
}

export function Breadcrumbs({ items }: { items: Crumb[] }) {
  return (
    <nav aria-label="Breadcrumb" className="mb-2 flex flex-wrap items-center gap-1 text-xs text-ink-muted">
      {items.map((item, position) => (
        <span key={`${item.label}-${position}`} className="flex items-center gap-1">
          {position > 0 && <ChevronRight className="h-3 w-3 text-ink-faint" />}
          {item.href ? (
            <Link href={item.href} className="hover:text-ink hover:underline">
              {item.label}
            </Link>
          ) : (
            <span className="text-ink">{item.label}</span>
          )}
        </span>
      ))}
    </nav>
  );
}

export function PageHeader({
  title,
  subtitle,
  actions,
  crumbs,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  crumbs?: Crumb[];
}) {
  return (
    <header className="mb-6">
      {crumbs && <Breadcrumbs items={crumbs} />}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-2xl font-semibold tracking-tight text-ink">{title}</h1>
          {subtitle && <p className="mt-1 max-w-3xl text-sm text-ink-muted">{subtitle}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
    </header>
  );
}

export function ProgressBar({
  value,
  max,
  tone = "accent",
  label,
}: {
  value: number;
  max: number;
  tone?: "accent" | "ok" | "warn";
  label?: string;
}) {
  const percent = max === 0 ? 0 : Math.min(100, Math.round((value / max) * 100));
  const fill = { accent: "bg-brand", ok: "bg-ok", warn: "bg-warn" }[tone];
  return (
    <div
      role="progressbar"
      aria-valuenow={value}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-label={label}
      className="h-2 w-full overflow-hidden rounded-full bg-surface-2"
    >
      <div className={clsx("h-full rounded-full transition-all duration-700", fill)} style={{ width: `${percent}%` }} />
    </div>
  );
}

export type TileTone = "accent" | "user" | "reason" | "tool" | "ok";

// Spelled out so Tailwind's class scan finds each name.
const TILE_CLASS: Record<TileTone, string> = {
  accent: "tile-accent",
  user: "tile-user",
  reason: "tile-reason",
  tool: "tile-tool",
  ok: "tile-ok",
};

export function IconTile({ tone = "accent", children }: { tone?: TileTone; children: ReactNode }) {
  return <span className={clsx("tile", TILE_CLASS[tone])}>{children}</span>;
}

export function Stat({
  label,
  value,
  hint,
  icon,
  tone = "accent",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  icon?: ReactNode;
  tone?: TileTone;
}) {
  return (
    <div className="card flex items-center gap-3.5 p-4">
      {icon && <IconTile tone={tone}>{icon}</IconTile>}
      <div className="min-w-0">
        <div className="label">{label}</div>
        <div className="text-2xl font-semibold leading-tight tabular-nums text-ink">{value}</div>
        {hint && <div className="truncate text-xs text-ink-muted">{hint}</div>}
      </div>
    </div>
  );
}

const RING_RADIUS = 42;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

/** A circular progress mark; `light` draws it for the gradient hero. */
export function ProgressRing({ value, max, label, light = false }: { value: number; max: number; label: string; light?: boolean }) {
  const fraction = max === 0 ? 0 : Math.min(1, value / max);
  const track = light ? "rgb(255 255 255 / 0.25)" : "rgb(var(--border))";
  const arc = light ? "white" : "rgb(var(--accent))";
  return (
    <div role="progressbar" aria-valuenow={value} aria-valuemin={0} aria-valuemax={max} aria-label={label} className="relative h-24 w-24 shrink-0">
      <svg viewBox="0 0 100 100" className="h-full w-full -rotate-90">
        <circle cx="50" cy="50" r={RING_RADIUS} fill="none" stroke={track} strokeWidth="9" />
        <circle
          cx="50" cy="50" r={RING_RADIUS} fill="none" stroke={arc} strokeWidth="9" strokeLinecap="round"
          strokeDasharray={RING_CIRCUMFERENCE} strokeDashoffset={RING_CIRCUMFERENCE * (1 - fraction)}
          className="transition-all duration-700"
        />
      </svg>
      <div className={clsx("absolute inset-0 grid place-items-center text-lg font-semibold tabular-nums", light ? "text-white" : "text-ink")}>
        {Math.round(fraction * 100)}%
      </div>
    </div>
  );
}

export function EmptyState({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="card flex flex-col items-center gap-2 px-6 py-12 text-center">
      {icon && <div className="text-ink-faint">{icon}</div>}
      <p className="font-medium text-ink">{title}</p>
      {children && <div className="max-w-md text-sm text-ink-muted">{children}</div>}
    </div>
  );
}

export function Avatar({ name, className }: { name: string; className?: string }) {
  const letters = name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("");
  return (
    <span className={clsx("grid shrink-0 place-items-center rounded-full bg-brand font-semibold text-white", className ?? "h-9 w-9 text-xs")}>
      {letters}
    </span>
  );
}
