import { NextResponse } from "next/server";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { addCustomCriterion } from "@/lib/review-service";
import { getStore } from "@/lib/server";

type Params = { params: Promise<{ key: string }> };

/** Adds a criterion of the caller's own to one message: { turnIndex, text, weight, category? }. */
export async function POST(req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key } = await params;
    const row = await addCustomCriterion(await getStore(), doctor, key, await readJsonObject(req));
    return NextResponse.json({ id: row.id }, { status: 201 });
  });
}
