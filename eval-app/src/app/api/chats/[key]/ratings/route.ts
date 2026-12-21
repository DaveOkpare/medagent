import { NextResponse } from "next/server";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { parseRatingInput, saveRating } from "@/lib/review-service";
import { getStore } from "@/lib/server";

type Params = { params: Promise<{ key: string }> };

/** Marks one criterion on one message: { turnIndex, criterionId, verdict: "met" | "not_met" | "na" | null, comment }. */
export async function PUT(req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key } = await params;
    await saveRating(await getStore(), doctor, key, parseRatingInput(await readJsonObject(req)));
    return NextResponse.json({ ok: true });
  });
}
