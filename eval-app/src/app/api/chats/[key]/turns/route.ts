import { NextResponse } from "next/server";
import { addTurn } from "@/lib/added-turn-service";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { getStore } from "@/lib/server";

type Params = { params: Promise<{ key: string }> };

/** Adds a message after an existing one: { afterTurnIndex, role: "user" | "assistant", content, reason }. */
export async function POST(req: Request, { params }: Params) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const { key } = await params;
    const row = await addTurn(await getStore(), doctor, key, await readJsonObject(req));
    return NextResponse.json({ turnIndex: row.turn_index }, { status: 201 });
  });
}
