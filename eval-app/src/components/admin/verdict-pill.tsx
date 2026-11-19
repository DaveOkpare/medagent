import clsx from "clsx";
import type { Verdict } from "@/lib/types";

const LABEL: Record<Verdict, string> = { met: "Met", not_met: "Not met", na: "N/A" };

export function VerdictPill({ verdict, isPenalty }: { verdict: Verdict | null; isPenalty: boolean }) {
  if (verdict === null) return <span className="text-xs text-ink-faint">unrated</span>;
  return (
    <span
      className={clsx(
        "inline-block rounded-md border px-2 py-0.5 text-xs font-medium",
        verdict === "met" && (isPenalty ? "border-danger/40 bg-danger/10 text-danger" : "border-ok/40 bg-ok/10 text-ok"),
        verdict === "not_met" && "border-border bg-surface-2 text-ink-muted",
        verdict === "na" && "border-dashed border-ink-faint text-ink-faint",
      )}
    >
      {LABEL[verdict]}
    </span>
  );
}
