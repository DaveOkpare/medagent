import { NextResponse } from "next/server";
import { claimNextEvalChat } from "@/lib/assignment-service";
import { requireDoctor, respond } from "@/lib/guard";
import { getStore } from "@/lib/server";

/** Gives the signed-in doctor the next evaluation chat: unseen ones first, then ones another doctor has scored. */
export async function POST() {
  return respond(async () => {
    const doctor = await requireDoctor();
    return NextResponse.json({ sessionKey: await claimNextEvalChat(await getStore(), doctor) });
  });
}
