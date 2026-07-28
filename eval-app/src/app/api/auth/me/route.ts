import { NextResponse } from "next/server";
import { contributionFor, getCurrentDoctor } from "@/lib/auth";

export async function GET() {
  const doctor = await getCurrentDoctor();
  if (!doctor) return NextResponse.json({ doctor: null }, { status: 401 });
  return NextResponse.json({ doctor, contribution: contributionFor(doctor.id) });
}
