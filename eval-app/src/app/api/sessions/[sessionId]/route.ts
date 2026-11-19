import { NextResponse } from "next/server";
import { getReviewBundle, saveSession } from "@/lib/repo";
import { recordEdits, recordVerified } from "@/lib/auth";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { isAssigned, ReviewError } from "@/lib/review-shared";
import type { ChatSession, ReviewStatus } from "@/lib/types";

const REVIEW_STATUSES: ReviewStatus[] = ["untouched", "in_progress", "verified"];

type SessionPatch = Partial<Pick<ChatSession, "turns" | "reviewStatus" | "systemPrompt">>;

function parsePatch(body: Record<string, unknown>): SessionPatch {
  const patch: SessionPatch = {};
  if (body.turns !== undefined) {
    if (!Array.isArray(body.turns)) throw new ReviewError(400, "turns must be a list.");
    patch.turns = body.turns as ChatSession["turns"];
  }
  if (body.reviewStatus !== undefined) {
    if (!REVIEW_STATUSES.includes(body.reviewStatus as ReviewStatus)) {
      throw new ReviewError(400, "Unknown reviewStatus.");
    }
    patch.reviewStatus = body.reviewStatus as ReviewStatus;
  }
  if (body.systemPrompt !== undefined) {
    if (body.systemPrompt !== null && typeof body.systemPrompt !== "string") {
      throw new ReviewError(400, "systemPrompt must be text.");
    }
    patch.systemPrompt = body.systemPrompt as string | null;
  }
  return patch;
}

export async function GET(
  _req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    if (!doctor.isAdmin && !isAssigned(sessionId, doctor.id)) {
      throw new ReviewError(403, "This session is not assigned to you.");
    }
    const bundle = await getReviewBundle(sessionId);
    if (!bundle) throw new ReviewError(404, "not found");
    return NextResponse.json(bundle);
  });
}

export async function PATCH(
  req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  return respond(async () => {
    const { sessionId } = await params;
    const doctor = await requireDoctor();
    if (!isAssigned(sessionId, doctor.id)) throw new ReviewError(403, "This session is not assigned to you.");
    const patch = parsePatch(await readJsonObject(req));
    const session = await saveSession(sessionId, patch);
    if (!session) throw new ReviewError(404, "not found");

    if (patch.turns) recordEdits(doctor.id, 1); // one edit event per save
    if (patch.reviewStatus === "verified") recordVerified(doctor.id, sessionId);
    return NextResponse.json({ session });
  });
}
