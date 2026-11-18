import { redirect } from "next/navigation";
import { listQueue } from "@/lib/assignment-repo";
import { getCurrentDoctor } from "@/lib/auth";
import { QueueClient } from "@/components/queue-client";

export const dynamic = "force-dynamic";

export default async function QueuePage() {
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect("/login");
  const items = await listQueue(doctor.id);
  const remaining = items.filter((i) => i.raterStatus !== "submitted").length;

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-8 sm:px-6">
      <div className="mb-6">
        <h1 className="text-2xl font-semibold tracking-tight text-ink">Review queue</h1>
        <p className="mt-1 text-sm text-ink-muted">
          {items.length === 0
            ? "Nothing is assigned to you yet. An admin assigns sessions; each one is rated independently by two reviewers."
            : remaining === 0
              ? "All your assigned sessions are submitted — thank you."
              : `${remaining} session${remaining === 1 ? "" : "s"} awaiting your review.`}{" "}
          You are rater <span className="font-mono text-ink">{doctor.raterId}</span>; open a session to verify the
          conversation and mark each rubric criterion.
        </p>
      </div>
      <QueueClient items={items} />
    </div>
  );
}
