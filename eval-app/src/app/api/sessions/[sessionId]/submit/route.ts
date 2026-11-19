import { NextResponse } from "next/server";
import { requireDoctor, respond } from "@/lib/guard";
import { submitReview } from "@/lib/rating-repo";

/** Completes the signed-in rater's review of this session (all criteria rated). */
export async function POST(
  _req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    const submittedAt = await submitReview(sessionId, doctor.id);
    return NextResponse.json({ ok: true, submittedAt });
  });
}
