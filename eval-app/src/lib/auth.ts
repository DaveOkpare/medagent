/**
 * Doctor accounts + per-reviewer contribution tracking, currently backed by
 * in-memory mock stores (see the "Wiring the real database" section of
 * eval-app/README.md). This is intentionally the same seam pattern as
 * repo.ts: every function here is `async` even though the mock
 * implementation doesn't need to be, so swapping in real DB queries later
 * touches no caller.
 *
 * Known mock-phase limitation: this state does not survive a serverless cold
 * start or persist across multiple deployed instances. Fine for local dev /
 * a single long-lived process; not fine for a multi-instance Vercel deploy —
 * that's exactly the gap DATABASE_URL wiring closes.
 *
 * Pinned to `globalThis`, not plain module-scope `const`s: Next.js's dev
 * server compiles each route handler as its own on-demand entry, and a
 * plain module-level singleton can end up instantiated more than once across
 * different route bundles in the same process (e.g. /api/auth/register and
 * /api/auth/login silently holding two separate, empty Maps) -- a register
 * that "succeeds" but a login that then can't find the account. `globalThis`
 * is the one object actually shared process-wide regardless of which bundle
 * created it; this is the same fix commonly used for Prisma-client
 * singletons in Next.js apps. See eval-app/src/lib/repo.ts for the same
 * pattern applied to session data.
 */
import { cookies } from "next/headers";
import bcrypt from "bcryptjs";
import { SESSION_COOKIE, SESSION_MAX_AGE, signSession, verifySession } from "./jwt";
import type { Contribution, ContributorRow, Doctor } from "./types";

interface DoctorRecord extends Doctor {
  passwordHash: string;
}

interface AuthStore {
  doctorsById: Map<string, DoctorRecord>;
  doctorsByEmail: Map<string, string>; // normalized email -> id
  contributions: Map<string, Contribution>; // doctorId -> counts
  verifiedSessionKeys: Set<string>; // `${doctorId}:${sessionId}`, dedupes recordVerified
}

const globalForAuth = globalThis as unknown as { __medagentAuthStore?: AuthStore };

const store: AuthStore =
  globalForAuth.__medagentAuthStore ??
  (globalForAuth.__medagentAuthStore = {
    doctorsById: new Map(),
    doctorsByEmail: new Map(),
    contributions: new Map(),
    verifiedSessionKeys: new Set(),
  });

const { doctorsById, doctorsByEmail, contributions, verifiedSessionKeys } = store;

function normalizeEmail(email: string): string {
  return email.trim().toLowerCase();
}

function toPublicDoctor(rec: DoctorRecord): Doctor {
  const { passwordHash: _passwordHash, ...doctor } = rec;
  return doctor;
}

function ensureContribution(doctorId: string): Contribution {
  let c = contributions.get(doctorId);
  if (!c) {
    c = { sessionsVerified: 0, turnsEdited: 0 };
    contributions.set(doctorId, c);
  }
  return c;
}

export async function registerDoctor(
  email: string,
  fullName: string,
  password: string,
): Promise<{ ok: true; doctor: Doctor } | { ok: false; error: string }> {
  const normalized = normalizeEmail(email);
  if (doctorsByEmail.has(normalized)) {
    return { ok: false, error: "An account with that email already exists." };
  }
  if (password.length < 8) {
    return { ok: false, error: "Password must be at least 8 characters." };
  }

  const isFirstAccount = doctorsById.size === 0;
  const id = crypto.randomUUID();
  const passwordHash = await bcrypt.hash(password, 10);
  const record: DoctorRecord = {
    id,
    email: normalized,
    fullName: fullName.trim() || normalized.split("@")[0],
    isAdmin: isFirstAccount,
    passwordHash,
  };
  doctorsById.set(id, record);
  doctorsByEmail.set(normalized, id);
  ensureContribution(id);

  return { ok: true, doctor: toPublicDoctor(record) };
}

export async function verifyCredentials(email: string, password: string): Promise<Doctor | null> {
  const id = doctorsByEmail.get(normalizeEmail(email));
  if (!id) return null;
  const record = doctorsById.get(id);
  if (!record) return null;
  const valid = await bcrypt.compare(password, record.passwordHash);
  return valid ? toPublicDoctor(record) : null;
}

export async function createSessionCookie(doctor: Doctor): Promise<void> {
  const token = await signSession(doctor);
  const store = await cookies();
  store.set(SESSION_COOKIE, token, {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "lax",
    path: "/",
    maxAge: SESSION_MAX_AGE,
  });
}

export async function clearSessionCookie(): Promise<void> {
  const store = await cookies();
  store.delete(SESSION_COOKIE);
}

export async function getCurrentDoctor(): Promise<Doctor | null> {
  const store = await cookies();
  const token = store.get(SESSION_COOKIE)?.value;
  if (!token) return null;
  const claims = await verifySession(token);
  if (!claims) return null;
  const record = doctorsById.get(claims.sub);
  return record ? toPublicDoctor(record) : null;
}

/** One edit-save event. Called once per PATCH that includes a `turns` diff,
 * regardless of how many individual turns changed in that save. */
export function recordEdits(doctorId: string, count: number): void {
  const c = ensureContribution(doctorId);
  c.turnsEdited += count;
}

/** Idempotent per (doctor, session) pair — re-saving an already-verified
 * session (e.g. a stray PATCH after the button was already clicked) must not
 * inflate the count. */
export function recordVerified(doctorId: string, sessionId: string): void {
  const key = `${doctorId}:${sessionId}`;
  if (verifiedSessionKeys.has(key)) return;
  verifiedSessionKeys.add(key);
  const c = ensureContribution(doctorId);
  c.sessionsVerified += 1;
}

export function contributionFor(doctorId: string): Contribution {
  return { ...ensureContribution(doctorId) };
}

export function allContributions(): ContributorRow[] {
  return Array.from(doctorsById.values())
    .map((doctor) => ({
      doctor: toPublicDoctor(doctor),
      ...ensureContribution(doctor.id),
    }))
    .sort((a, b) => b.sessionsVerified - a.sessionsVerified || b.turnsEdited - a.turnsEdited);
}
