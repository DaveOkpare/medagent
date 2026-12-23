import { NextResponse } from "next/server";
import { claimNextTrainChat } from "@/lib/assignment-service";
import { requireDoctor, respond } from "@/lib/guard";
import { getStore } from "@/lib/server";

/** Gives the doctor a training chat, once every evaluation chat has been scored twice. */
export async function POST() {
  return respond(async () => {
    const doctor = await requireDoctor();
    return NextResponse.json({ sessionKey: await claimNextTrainChat(await getStore(), doctor) });
  });
}
