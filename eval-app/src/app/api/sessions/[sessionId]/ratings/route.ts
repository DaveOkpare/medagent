import { NextResponse } from "next/server";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { getOwnRatings, saveRating } from "@/lib/rating-repo";
import { ReviewError } from "@/lib/review-shared";
import type { Verdict } from "@/lib/types";

/** The signed-in rater's own ratings for this session -- never anyone else's. */
export async function GET(
  _req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    return NextResponse.json({ ratings: await getOwnRatings(sessionId, doctor.id) });
  });
}

/** Body: { criterionId, verdict: "met" | "not_met" | "na" | null, comment? }.
 * A null verdict clears the rating. */
export async function PUT(
  req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    const body = await readJsonObject(req);
    if (typeof body.criterionId !== "string" || !body.criterionId) {
      throw new ReviewError(400, "criterionId is required.");
    }
    if (body.comment !== undefined && typeof body.comment !== "string") {
      throw new ReviewError(400, "comment must be text.");
    }
    await saveRating({
      sessionId,
      userId: doctor.id,
      criterionId: body.criterionId,
      verdict: (body.verdict ?? null) as Verdict | null,
      comment: (body.comment as string | undefined) ?? "",
    });
    return NextResponse.json({ ok: true });
  });
}
