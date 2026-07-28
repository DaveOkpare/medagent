import clsx from "clsx";
import { CircleCheck, CircleDashed, CircleDot } from "lucide-react";
import type { ReviewStatus } from "@/lib/types";

const CONFIG: Record<
  ReviewStatus,
  { label: string; className: string; Icon: typeof CircleDot }
> = {
  untouched: {
    label: "Not started",
    className: "text-ink-muted",
    Icon: CircleDashed,
  },
  in_progress: {
    label: "In progress",
    className: "text-warn",
    Icon: CircleDot,
  },
  verified: {
    label: "Verified",
    className: "text-ok",
    Icon: CircleCheck,
  },
};

export function StatusBadge({ status, className }: { status: ReviewStatus; className?: string }) {
  const { label, className: c, Icon } = CONFIG[status];
  return (
    <span className={clsx("inline-flex items-center gap-1.5 text-xs font-medium", c, className)}>
      <Icon className="h-3.5 w-3.5" />
      {label}
    </span>
  );
}
