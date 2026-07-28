import { NextResponse } from "next/server";
import { createSessionCookie, registerDoctor } from "@/lib/auth";

export async function POST(req: Request) {
  const { email, fullName, password } = (await req.json()) as {
    email?: string;
    fullName?: string;
    password?: string;
  };
  if (!email || !password) {
    return NextResponse.json({ error: "Email and password are required." }, { status: 400 });
  }
  const result = await registerDoctor(email, fullName ?? "", password);
  if (!result.ok) return NextResponse.json({ error: result.error }, { status: 409 });
  await createSessionCookie(result.doctor);
  return NextResponse.json({ doctor: result.doctor });
}
