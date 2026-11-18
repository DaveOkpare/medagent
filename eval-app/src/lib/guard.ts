/**
 * Authentication and role checks for API route handlers. Middleware only
 * confirms a valid cookie; these re-check the account in the database (so a
 * stale cookie cannot keep admin rights) and map failures to HTTP statuses.
 */
import { NextResponse } from "next/server";
import { getCurrentDoctor } from "./auth";
import { ReviewError } from "./review-shared";
import type { Doctor } from "./types";

export async function requireDoctor(): Promise<Doctor> {
  const doctor = await getCurrentDoctor();
  if (!doctor) throw new ReviewError(401, "Not signed in.");
  return doctor;
}

export async function requireAdmin(): Promise<Doctor> {
  const doctor = await requireDoctor();
  if (!doctor.isAdmin) throw new ReviewError(403, "Admins only.");
  return doctor;
}

/** Wraps a handler so ReviewError becomes its own status and anything else a
 * 500 (logged, not leaked). */
export async function respond(handler: () => Promise<NextResponse>): Promise<NextResponse> {
  try {
    return await handler();
  } catch (error) {
    if (error instanceof ReviewError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    console.error(error);
    return NextResponse.json({ error: "Internal error." }, { status: 500 });
  }
}

/** Parses a JSON request body, or 400 if it is not a JSON object. */
export async function readJsonObject(req: Request): Promise<Record<string, unknown>> {
  try {
    const body: unknown = await req.json();
    if (typeof body === "object" && body !== null && !Array.isArray(body)) {
      return body as Record<string, unknown>;
    }
  } catch {
    // fall through to the error below
  }
  throw new ReviewError(400, "Request body must be a JSON object.");
}
