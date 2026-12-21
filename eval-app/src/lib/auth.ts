/**
 * Sign-in state for server components and route handlers: a signed session
 * cookie (jwt.ts) that names the account, re-read from the database on every
 * request so a stale cookie cannot keep admin rights. Passwords are checked by
 * the auth provider (bcrypt on SQLite, Supabase Auth on Supabase).
 */
import { cookies } from "next/headers";
import { SESSION_COOKIE, SESSION_MAX_AGE, signSession, verifySession } from "./jwt";
import { getStore } from "./server";
import { getAuthProvider } from "./store/index";
import type { Doctor } from "./types";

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
  await getStore();
  return getAuthProvider().getById(claims.sub);
}

export async function registerDoctor(email: string, fullName: string, password: string) {
  await getStore();
  return getAuthProvider().register(email, fullName, password);
}

export async function verifyCredentials(email: string, password: string): Promise<Doctor | null> {
  await getStore();
  return getAuthProvider().verify(email, password);
}

export async function listDoctors(): Promise<Doctor[]> {
  await getStore();
  return getAuthProvider().list();
}
