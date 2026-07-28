import { NextResponse } from "next/server";
import { getReviewBundle, saveSession } from "@/lib/repo";
import { getCurrentDoctor, recordEdits, recordVerified } from "@/lib/auth";
import type { ChatSession } from "@/lib/types";

export async function GET(
  _req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  const { sessionId } = await params;
  const bundle = await getReviewBundle(sessionId);
  if (!bundle) return NextResponse.json({ error: "not found" }, { status: 404 });
  return NextResponse.json(bundle);
}

export async function PATCH(
  req: Request,
  { params }: { params: Promise<{ sessionId: string }> },
) {
  const { sessionId } = await params;
  const patch = (await req.json()) as Partial<
    Pick<ChatSession, "turns" | "reviewStatus" | "systemPrompt">
  >;
  const session = await saveSession(sessionId, patch);
  if (!session) return NextResponse.json({ error: "not found" }, { status: 404 });

  // Attribute the work to the signed-in reviewer.
  const doctor = await getCurrentDoctor();
  if (doctor) {
    if (patch.turns) recordEdits(doctor.id, 1); // one edit event per save
    if (patch.reviewStatus === "verified") recordVerified(doctor.id, sessionId);
  }

  return NextResponse.json({ session });
}
