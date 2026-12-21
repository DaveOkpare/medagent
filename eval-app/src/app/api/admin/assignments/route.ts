import { NextResponse } from "next/server";
import { assignRater, unassignRater } from "@/lib/assignment-service";
import { readJsonObject, requireAdmin, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";

async function readTarget(req: Request): Promise<{ sessionKey: string; userId: string }> {
  const body = await readJsonObject(req);
  if (typeof body.sessionKey !== "string" || typeof body.userId !== "string") {
    throw new ReviewError(400, "sessionKey and userId are required.");
  }
  return { sessionKey: body.sessionKey, userId: body.userId };
}

/** Manual assignment: { sessionKey, userId }. */
export async function POST(req: Request) {
  return respond(async () => {
    const admin = await requireAdmin();
    const { sessionKey, userId } = await readTarget(req);
    await assignRater(await getStore(), sessionKey, userId, admin.id);
    return NextResponse.json({ ok: true });
  });
}

/** Withdraws an assignment the rater has not started: { sessionKey, userId }. */
export async function DELETE(req: Request) {
  return respond(async () => {
    await requireAdmin();
    const { sessionKey, userId } = await readTarget(req);
    await unassignRater(await getStore(), sessionKey, userId);
    return NextResponse.json({ ok: true });
  });
}
