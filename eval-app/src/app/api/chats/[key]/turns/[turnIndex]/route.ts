import { NextResponse } from "next/server";
import { deleteAddedTurn, updateAddedTurn } from "@/lib/added-turn-service";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";

type Params = { params: Promise<{ key: string; turnIndex: string }> };

function indexOf(raw: string): number {
  const turnIndex = Number(raw);
  if (!Number.isInteger(turnIndex)) throw new ReviewError(400, "turnIndex must be a whole number.");
  return turnIndex;
}

/** Rewords a message the caller added, while nobody else has built on it: { content, reason }. */
export async function PATCH(req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key, turnIndex } = await params;
    await updateAddedTurn(await getStore(), doctor, key, indexOf(turnIndex), await readJsonObject(req));
    return NextResponse.json({ ok: true });
  });
}

export async function DELETE(_req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key, turnIndex } = await params;
    await deleteAddedTurn(await getStore(), doctor, key, indexOf(turnIndex));
    return NextResponse.json({ ok: true });
  });
}
