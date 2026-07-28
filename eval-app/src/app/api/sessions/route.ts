import { NextResponse } from "next/server";
import { listQueue } from "@/lib/repo";

export async function GET() {
  const items = await listQueue();
  return NextResponse.json({ items });
}
