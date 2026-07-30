/**
 * Session JWT signing/verification — split out from auth.ts so middleware.ts
 * (which runs on the Edge runtime, no Node APIs) can verify a session cookie
 * without pulling in auth.ts's Node-only bits (bcryptjs, next/headers cookie
 * mutation). `jose` is edge-compatible, which is why it's the JWT lib here
 * instead of e.g. jsonwebtoken.
 */
import { SignJWT, jwtVerify } from "jose";
import type { Doctor } from "./types";

export const SESSION_COOKIE = "medagent_session";
// Keep these in sync: the duration string drives the JWT's own `exp` claim,
// the seconds value drives the cookie's Max-Age. jose's setExpirationTime
// parses duration strings like "24h" but not raw "86400s" reliably, so the
// two are spelled out separately rather than derived from one constant.
const SESSION_TTL_DURATION = "24h";
const SESSION_TTL_SECONDS = 60 * 60 * 24;

export interface SessionClaims {
  sub: string;
  email: string;
  fullName: string;
  isAdmin: boolean;
}

function secretKey(): Uint8Array {
  const secret = process.env.AUTH_SECRET || "medagent-eval-app-insecure-dev-secret";
  if (!process.env.AUTH_SECRET && process.env.NODE_ENV === "production") {
    // Loud, not silent: an insecure fallback signing production session
    // cookies is a real vulnerability, not just a dev inconvenience.
    console.warn(
      "[auth] AUTH_SECRET is not set in production — falling back to an insecure default signing key.",
    );
  }
  return new TextEncoder().encode(secret);
}

export async function signSession(doctor: Doctor): Promise<string> {
  return new SignJWT({ email: doctor.email, fullName: doctor.fullName, isAdmin: doctor.isAdmin })
    .setProtectedHeader({ alg: "HS256" })
    .setSubject(doctor.id)
    .setIssuedAt()
    .setExpirationTime(SESSION_TTL_DURATION)
    .sign(secretKey());
}

export async function verifySession(token: string): Promise<SessionClaims | null> {
  try {
    const { payload } = await jwtVerify(token, secretKey());
    if (typeof payload.sub !== "string" || typeof payload.email !== "string") return null;
    return {
      sub: payload.sub,
      email: payload.email,
      fullName: typeof payload.fullName === "string" ? payload.fullName : "",
      isAdmin: Boolean(payload.isAdmin),
    };
  } catch {
    return null;
  }
}

export const SESSION_MAX_AGE = SESSION_TTL_SECONDS;
