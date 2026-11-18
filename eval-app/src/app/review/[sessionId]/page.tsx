import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { getCurrentDoctor } from "@/lib/auth";
import { getReviewBundle } from "@/lib/repo";
import { getReviewState } from "@/lib/rating-repo";
import { ReviewWorkspace } from "@/components/review/workspace";

export const dynamic = "force-dynamic";

export default async function ReviewPage({
  params,
}: {
  params: Promise<{ sessionId: string }>;
}) {
  const { sessionId } = await params;
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect(`/login?next=/review/${sessionId}`);
  const bundle = await getReviewBundle(sessionId);
  if (!bundle) notFound();

  // A rater only ever opens sessions assigned to them.
  const state = await getReviewState(sessionId, doctor.id);
  if (!state) {
    return (
      <div className="mx-auto max-w-md px-4 py-16 text-center">
        <h1 className="text-xl font-semibold text-ink">Not assigned to you</h1>
        <p className="mt-2 text-sm text-ink-muted">
          Session {sessionId} is not in your queue. An admin assigns sessions to raters.
        </p>
        <div className="mt-5 flex justify-center gap-2">
          <Link href="/" className="btn-ghost">
            Back to queue
          </Link>
          {doctor.isAdmin && (
            <Link href="/admin" className="btn-ghost">
              Admin
            </Link>
          )}
        </div>
      </div>
    );
  }

  return (
    <ReviewWorkspace
      bundle={bundle}
      raterId={doctor.raterId}
      criteria={state.criteria}
      initialRatings={state.ratings}
      initialSubmittedAt={state.submittedAt}
    />
  );
}
