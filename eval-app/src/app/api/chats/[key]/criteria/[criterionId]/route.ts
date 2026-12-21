import { NextResponse } from "next/server";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { deleteCustomCriterion, updateCustomCriterion } from "@/lib/review-service";
import { getStore } from "@/lib/server";

type Params = { params: Promise<{ key: string; criterionId: string }> };

/** Changes the wording or weight of a criterion the caller added (while nobody else has rated it). */
export async function PATCH(req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key, criterionId } = await params;
    await updateCustomCriterion(await getStore(), doctor, key, criterionId, await readJsonObject(req));
    return NextResponse.json({ ok: true });
  });
}

export async function DELETE(_req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key, criterionId } = await params;
    await deleteCustomCriterion(await getStore(), doctor, key, criterionId);
    return NextResponse.json({ ok: true });
  });
}
