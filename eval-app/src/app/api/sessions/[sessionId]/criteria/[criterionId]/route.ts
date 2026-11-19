import { NextResponse } from "next/server";
import { deleteCustomCriterion, updateCustomCriterion } from "@/lib/criteria-repo";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";

type RouteContext = { params: Promise<{ sessionId: string; criterionId: string }> };

/** Same body as the POST. Only the author, and only while no other rater has
 * rated the criterion. */
export async function PATCH(req: Request, { params }: RouteContext) {
  return respond(async () => {
    const { sessionId, criterionId } = await params;
    const doctor = await requireDoctor();
    const body = await readJsonObject(req);
    return NextResponse.json({ criterion: await updateCustomCriterion(sessionId, criterionId, doctor.id, body) });
  });
}

/** Same rule as PATCH. Also removes the author's rating of it. */
export async function DELETE(_req: Request, { params }: RouteContext) {
  return respond(async () => {
    const { sessionId, criterionId } = await params;
    const doctor = await requireDoctor();
    await deleteCustomCriterion(sessionId, criterionId, doctor.id);
    return NextResponse.json({ ok: true });
  });
}
