import { NextResponse } from "next/server";
import { requireAdmin, respond } from "@/lib/guard";
import { getComparison } from "@/lib/rating-repo";
import { ReviewError } from "@/lib/review-shared";

/** Side-by-side verdicts; only once both raters have submitted. */
export async function GET(
  _req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    await requireAdmin();
    const { sessionId } = await params;
    const comparison = await getComparison(sessionId);
    if (!comparison) throw new ReviewError(404, "Not double-rated yet.");
    return NextResponse.json(comparison);
  });
}
