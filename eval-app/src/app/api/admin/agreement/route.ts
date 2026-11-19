import { NextResponse } from "next/server";
import { requireAdmin, respond } from "@/lib/guard";
import { getAgreementSummary } from "@/lib/rating-repo";

export async function GET() {
  return respond(async () => {
    await requireAdmin();
    return NextResponse.json(await getAgreementSummary());
  });
}
