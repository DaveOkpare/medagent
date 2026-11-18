import { NextResponse } from "next/server";
import { autoAssign } from "@/lib/assignment-repo";
import { requireAdmin, respond } from "@/lib/guard";

/** Fills every session up to two raters, balanced across non-admin accounts. */
export async function POST() {
  return respond(async () => {
    const admin = await requireAdmin();
    return NextResponse.json(await autoAssign(admin.id));
  });
}
