import clsx from "clsx";
import { CircleCheck, CircleDashed, CircleDot } from "lucide-react";
import type { RaterStatus } from "@/lib/types";

const CONFIG: Record<
  RaterStatus,
  { label: string; className: string; Icon: typeof CircleDot }
> = {
  not_started: {
    label: "Not started",
    className: "text-ink-muted",
    Icon: CircleDashed,
  },
  in_progress: {
    label: "In progress",
    className: "text-warn",
    Icon: CircleDot,
  },
  submitted: {
    label: "Submitted",
    className: "text-ok",
    Icon: CircleCheck,
  },
};

/** A rater's own progress on one session. */
export function StatusBadge({ status, className }: { status: RaterStatus; className?: string }) {
  const { label, className: c, Icon } = CONFIG[status];
  return (
    <span className={clsx("inline-flex items-center gap-1.5 text-xs font-medium", c, className)}>
      <Icon className="h-3.5 w-3.5" />
      {label}
    </span>
  );
}
