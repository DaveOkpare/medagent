import { NextResponse } from "next/server";
import { addCustomCriterion, allCriteriaForSession } from "@/lib/criteria-repo";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { requireAssignedSession } from "@/lib/review-shared";

/** Every criterion this session is marked against, with the caller's edit rights
 * on the additions. */
export async function GET(
  _req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    const session = requireAssignedSession(sessionId, doctor.id);
    return NextResponse.json({ criteria: allCriteriaForSession(session, { kind: "rater", userId: doctor.id }) });
  });
}

/** Body: { text, side: "ai_agent" | "user_agent", weight: -10..10 but not 0, theme? }.
 * Adds a criterion to the session for both raters to mark. */
export async function POST(
  req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    const body = await readJsonObject(req);
    const criterion = await addCustomCriterion(sessionId, doctor.id, body);
    return NextResponse.json({ criterion }, { status: 201 });
  });
}
