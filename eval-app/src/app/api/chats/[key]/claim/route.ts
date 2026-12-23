import { NextResponse } from "next/server";
import { claimChatAsAdmin } from "@/lib/assignment-service";
import { requireAdmin, respond } from "@/lib/guard";
import { getStore } from "@/lib/server";

/** Lets an admin mark this chat. */
export async function POST(_req: Request, { params }: { params: Promise<{ key: string }> }) {
  return respond(async () => {
    const [admin, { key }] = await Promise.all([requireAdmin(), params]);
    await claimChatAsAdmin(await getStore(), admin, key);
    return NextResponse.json({ sessionKey: key });
  });
}
