import { listQueue } from "@/lib/repo";
import { QueueClient } from "@/components/queue-client";

export const dynamic = "force-dynamic";

export default async function QueuePage() {
  const items = await listQueue();
  const remaining = items.filter((i) => i.reviewStatus !== "verified").length;

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-8 sm:px-6">
      <div className="mb-6">
        <h1 className="text-2xl font-semibold tracking-tight text-ink">Review queue</h1>
        <p className="mt-1 text-sm text-ink-muted">
          {remaining === 0
            ? "All sessions reviewed — thank you."
            : `${remaining} session${remaining === 1 ? "" : "s"} awaiting your review.`}{" "}
          Open a session to verify and refine the conversation against the patient context and objective.
        </p>
      </div>
      <QueueClient items={items} />
    </div>
  );
}
