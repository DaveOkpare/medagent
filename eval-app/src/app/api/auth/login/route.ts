import { NextResponse } from "next/server";
import { createSessionCookie, verifyCredentials } from "@/lib/auth";

export async function POST(req: Request) {
  const { email, password } = (await req.json()) as { email?: string; password?: string };
  if (!email || !password) {
    return NextResponse.json({ error: "Email and password are required." }, { status: 400 });
  }
  const doctor = await verifyCredentials(email, password);
  if (!doctor) return NextResponse.json({ error: "Incorrect email or password." }, { status: 401 });
  await createSessionCookie(doctor);
  return NextResponse.json({ doctor });
}
