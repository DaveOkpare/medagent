import { NextResponse } from "next/server";
import { listAdminSessions, listRaterAccounts } from "@/lib/assignment-repo";
import { requireAdmin, respond } from "@/lib/guard";

export async function GET() {
  return respond(async () => {
    await requireAdmin();
    return NextResponse.json({ sessions: await listAdminSessions(), raters: await listRaterAccounts() });
  });
}
