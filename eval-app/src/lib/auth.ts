/**
 * Accounts, rater ids and per-reviewer contribution tracking, persisted in the
 * SQLite database (see db.ts). Every function stays `async` even where the
 * driver is synchronous, so moving to a networked database later touches no
 * caller.
 *
 * The first account ever registered becomes the admin. Every account gets a
 * stable, anonymised rater id ("R001", "R002", ...) allocated at registration;
 * it is stored on every rating and is the only identity exports carry.
 */
import { cookies } from "next/headers";
import bcrypt from "bcryptjs";
import { getDb, nowIso, type Db } from "./db";
import { SESSION_COOKIE, SESSION_MAX_AGE, signSession, verifySession } from "./jwt";
import type { Contribution, ContributorRow, Doctor } from "./types";

const MIN_PASSWORD_LENGTH = 8;
const BCRYPT_COST = 10;
const RATER_ID_PREFIX = "R";
const RATER_ID_DIGITS = 3;

interface UserRow {
  id: string;
  rater_id: string;
  email: string;
  full_name: string;
  password_hash: string;
  is_admin: number;
}

const USER_COLUMNS = "id, rater_id, email, full_name, password_hash, is_admin";

function normalizeEmail(email: string): string {
  return email.trim().toLowerCase();
}

function toDoctor(row: Omit<UserRow, "password_hash">): Doctor {
  return {
    id: row.id,
    raterId: row.rater_id,
    email: row.email,
    fullName: row.full_name,
    isAdmin: row.is_admin === 1,
  };
}

function formatRaterId(sequence: number): string {
  return `${RATER_ID_PREFIX}${String(sequence).padStart(RATER_ID_DIGITS, "0")}`;
}

function nextRaterId(db: Db): string {
  const { highest } = db
    .prepare("SELECT COALESCE(MAX(CAST(SUBSTR(rater_id, 2) AS INTEGER)), 0) AS highest FROM users")
    .get() as { highest: number };
  return formatRaterId(highest + 1);
}

function insertUser(db: Db, fields: { email: string; fullName: string; passwordHash: string }): Doctor {
  return db.transaction((): Doctor => {
    const { count } = db.prepare("SELECT COUNT(*) AS count FROM users").get() as { count: number };
    const row = {
      id: crypto.randomUUID(),
      rater_id: nextRaterId(db),
      email: fields.email,
      full_name: fields.fullName,
      is_admin: count === 0 ? 1 : 0,
    };
    db.prepare(
      `INSERT INTO users (id, rater_id, email, full_name, password_hash, is_admin, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ).run(row.id, row.rater_id, row.email, row.full_name, fields.passwordHash, row.is_admin, nowIso());
    db.prepare("INSERT INTO contributions (user_id) VALUES (?)").run(row.id);
    return toDoctor(row);
  })();
}

export async function registerDoctor(
  email: string,
  fullName: string,
  password: string,
): Promise<{ ok: true; doctor: Doctor } | { ok: false; error: string }> {
  const db = getDb();
  const normalized = normalizeEmail(email);
  if (db.prepare("SELECT 1 FROM users WHERE email = ?").get(normalized)) {
    return { ok: false, error: "An account with that email already exists." };
  }
  if (password.length < MIN_PASSWORD_LENGTH) {
    return { ok: false, error: `Password must be at least ${MIN_PASSWORD_LENGTH} characters.` };
  }
  const passwordHash = await bcrypt.hash(password, BCRYPT_COST);
  const displayName = fullName.trim() || normalized.split("@")[0];
  try {
    return { ok: true, doctor: insertUser(db, { email: normalized, fullName: displayName, passwordHash }) };
  } catch {
    // A concurrent registration took the email between the check and the insert.
    return { ok: false, error: "An account with that email already exists." };
  }
}

export async function verifyCredentials(email: string, password: string): Promise<Doctor | null> {
  const row = getDb()
    .prepare(`SELECT ${USER_COLUMNS} FROM users WHERE email = ?`)
    .get(normalizeEmail(email)) as UserRow | undefined;
  if (!row) return null;
  const valid = await bcrypt.compare(password, row.password_hash);
  return valid ? toDoctor(row) : null;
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
  const row = getDb().prepare(`SELECT ${USER_COLUMNS} FROM users WHERE id = ?`).get(claims.sub) as
    | UserRow
    | undefined;
  return row ? toDoctor(row) : null;
}

/** Every account, oldest first -- each one is also a rater. */
export function listDoctors(): Doctor[] {
  const rows = getDb().prepare(`SELECT ${USER_COLUMNS} FROM users ORDER BY rater_id`).all() as UserRow[];
  return rows.map(toDoctor);
}

/** One edit-save event. Called once per PATCH that includes a `turns` diff,
 * regardless of how many individual turns changed in that save. */
export function recordEdits(doctorId: string, count: number): void {
  getDb()
    .prepare("UPDATE contributions SET turns_edited = turns_edited + ? WHERE user_id = ?")
    .run(count, doctorId);
}

/** Idempotent per (doctor, session) pair -- re-saving an already-verified
 * session (e.g. a stray PATCH after the button was already clicked) must not
 * inflate the count. */
export function recordVerified(doctorId: string, sessionId: string): void {
  const db = getDb();
  const inserted = db
    .prepare("INSERT INTO session_verifications (user_id, session_id) VALUES (?, ?) ON CONFLICT DO NOTHING")
    .run(doctorId, sessionId);
  if (inserted.changes === 0) return;
  db.prepare("UPDATE contributions SET sessions_verified = sessions_verified + 1 WHERE user_id = ?").run(doctorId);
}

export function contributionFor(doctorId: string): Contribution {
  const row = getDb()
    .prepare("SELECT sessions_verified, turns_edited FROM contributions WHERE user_id = ?")
    .get(doctorId) as { sessions_verified: number; turns_edited: number } | undefined;
  return { sessionsVerified: row?.sessions_verified ?? 0, turnsEdited: row?.turns_edited ?? 0 };
}

export function allContributions(): ContributorRow[] {
  return listDoctors()
    .map((doctor) => ({ doctor, ...contributionFor(doctor.id) }))
    .sort((a, b) => b.sessionsVerified - a.sessionsVerified || b.turnsEdited - a.turnsEdited);
}
