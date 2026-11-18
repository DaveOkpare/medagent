import { NextResponse } from "next/server";
import { listQueue } from "@/lib/assignment-repo";
import { requireDoctor, respond } from "@/lib/guard";

/** The signed-in rater's own assigned sessions (finished ones included). */
export async function GET() {
  return respond(async () => {
    const doctor = await requireDoctor();
    return NextResponse.json({ items: await listQueue(doctor.id) });
  });
}
