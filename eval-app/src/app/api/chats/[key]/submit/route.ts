import { NextResponse } from "next/server";
import { requireDoctor, respond } from "@/lib/guard";
import { submitReview } from "@/lib/review-service";
import { getStore } from "@/lib/server";

type Params = { params: Promise<{ key: string }> };

/** Locks the caller's review once every visible criterion is marked. */
export async function POST(_req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key } = await params;
    await submitReview(await getStore(), doctor, key);
    return NextResponse.json({ ok: true });
  });
}
