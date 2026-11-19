import { NextResponse } from "next/server";
import { assignRater, unassignRater } from "@/lib/assignment-repo";
import { readJsonObject, requireAdmin, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-shared";

async function readTarget(req: Request): Promise<{ sessionId: string; userId: string }> {
  const body = await readJsonObject(req);
  if (typeof body.sessionId !== "string" || typeof body.userId !== "string") {
    throw new ReviewError(400, "sessionId and userId are required.");
  }
  return { sessionId: body.sessionId, userId: body.userId };
}

/** Manual assignment: { sessionId, userId }. */
export async function POST(req: Request) {
  return respond(async () => {
    const admin = await requireAdmin();
    const { sessionId, userId } = await readTarget(req);
    await assignRater(sessionId, userId, admin.id);
    return NextResponse.json({ ok: true });
  });
}

/** Withdraws an assignment the rater has not started: { sessionId, userId }. */
export async function DELETE(req: Request) {
  return respond(async () => {
    await requireAdmin();
    const { sessionId, userId } = await readTarget(req);
    await unassignRater(sessionId, userId);
    return NextResponse.json({ ok: true });
  });
}
