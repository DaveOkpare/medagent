import { NextResponse } from "next/server";
import { autoAssign } from "@/lib/assignment-service";
import { requireAdmin, respond } from "@/lib/guard";
import { getStore } from "@/lib/server";

/** Fills every conversation up to two raters, balancing the load. */
export async function POST() {
  return respond(async () => {
    const admin = await requireAdmin();
    return NextResponse.json(await autoAssign(await getStore(), admin.id));
  });
}
