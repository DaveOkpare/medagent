/**
 * Accounts. Profiles (role, rater id) always live in the `profiles` table;
 * what differs between backends is where passwords are checked: bcrypt hashes
 * in the `credentials` table for SQLite, Supabase Auth (email + password) for
 * Supabase. The first account ever registered becomes the admin, and every
 * account gets a stable anonymised rater id ("R001", ...).
 */
import bcrypt from "bcryptjs";
import { createClient } from "@supabase/supabase-js";
import { UniqueViolationError, selectOne, type Gateway } from "./gateway.ts";
import type { ProfileRow } from "./rows.ts";
import { createSupabaseClient, type SupabaseSettings } from "./supabase-gateway.ts";
import type { Doctor, Role } from "../types.ts";

export const MIN_PASSWORD_LENGTH = 8;
const BCRYPT_COST = 10;
const RATER_ID_PREFIX = "R";
const RATER_ID_DIGITS = 3;
const REGISTER_ATTEMPTS = 5;
const DUPLICATE_EMAIL = "An account with that email already exists.";

export type RegisterResult = { ok: true; doctor: Doctor } | { ok: false; error: string };

export interface ProfilePatch {
  role?: Role;
  engineerView?: boolean;
  fullName?: string;
}

export interface AuthProvider {
  register(email: string, fullName: string, password: string): Promise<RegisterResult>;
  verify(email: string, password: string): Promise<Doctor | null>;
  getById(id: string): Promise<Doctor | null>;
  list(): Promise<Doctor[]>;
  updateProfile(id: string, patch: ProfilePatch): Promise<Doctor | null>;
}

export function normalizeEmail(email: string): string {
  return email.trim().toLowerCase();
}

export function toDoctor(row: ProfileRow): Doctor {
  const isAdmin = row.role === "admin";
  return {
    id: row.id,
    raterId: row.rater_id,
    email: row.email,
    fullName: row.full_name,
    role: row.role,
    isAdmin,
    isEngineer: row.role === "engineer" || row.engineer_view,
    engineerView: row.engineer_view,
  };
}

function formatRaterId(sequence: number): string {
  return `${RATER_ID_PREFIX}${String(sequence).padStart(RATER_ID_DIGITS, "0")}`;
}

function sequenceOf(raterId: string): number {
  return Number.parseInt(raterId.slice(RATER_ID_PREFIX.length), 10) || 0;
}

interface NewProfile {
  id: string;
  email: string;
  fullName: string;
}

/** Inserts the profile with the next rater id; retries when two registrations race. */
export async function createProfile(gateway: Gateway, fields: NewProfile): Promise<Doctor | null> {
  for (let attempt = 0; attempt < REGISTER_ATTEMPTS; attempt += 1) {
    const existing = await gateway.select("profiles", {}, { columns: ["rater_id"] });
    const highest = existing.reduce((top, row) => Math.max(top, sequenceOf(row.rater_id)), 0);
    const row: ProfileRow = {
      id: fields.id,
      rater_id: formatRaterId(highest + 1),
      email: fields.email,
      full_name: fields.fullName,
      role: existing.length === 0 ? "admin" : "clinician",
      engineer_view: false,
      created_at: new Date().toISOString(),
    };
    try {
      await gateway.insert("profiles", row);
      return toDoctor(row);
    } catch (error) {
      if (!(error instanceof UniqueViolationError)) throw error;
      if (await selectOne(gateway, "profiles", { email: fields.email })) return null;
    }
  }
  const msg = "Could not allocate a rater id; try again.";
  throw new Error(msg);
}

function passwordProblem(password: string): string | null {
  return password.length < MIN_PASSWORD_LENGTH ? `Password must be at least ${MIN_PASSWORD_LENGTH} characters.` : null;
}

class ProfileDirectory {
  protected readonly gateway: Gateway;

  constructor(gateway: Gateway) {
    this.gateway = gateway;
  }

  async getById(id: string): Promise<Doctor | null> {
    const row = await selectOne(this.gateway, "profiles", { id });
    return row ? toDoctor(row) : null;
  }

  async list(): Promise<Doctor[]> {
    const rows = await this.gateway.select("profiles", {}, { orderBy: [["rater_id", "asc"]] });
    return rows.map(toDoctor);
  }

  async updateProfile(id: string, patch: ProfilePatch): Promise<Doctor | null> {
    const columns: Partial<ProfileRow> = {};
    if (patch.role !== undefined) columns.role = patch.role;
    if (patch.engineerView !== undefined) columns.engineer_view = patch.engineerView;
    if (patch.fullName !== undefined) columns.full_name = patch.fullName.trim();
    await this.gateway.update("profiles", { id }, columns);
    return this.getById(id);
  }

  protected async findByEmail(email: string): Promise<ProfileRow | null> {
    return selectOne(this.gateway, "profiles", { email: normalizeEmail(email) });
  }
}

export class SqliteAuthProvider extends ProfileDirectory implements AuthProvider {
  async register(email: string, fullName: string, password: string): Promise<RegisterResult> {
    const normalized = normalizeEmail(email);
    const problem = passwordProblem(password);
    if (problem) return { ok: false, error: problem };
    if (await this.findByEmail(normalized)) return { ok: false, error: DUPLICATE_EMAIL };
    const id = crypto.randomUUID();
    const doctor = await createProfile(this.gateway, {
      id,
      email: normalized,
      fullName: fullName.trim() || normalized.split("@")[0],
    });
    if (!doctor) return { ok: false, error: DUPLICATE_EMAIL };
    await this.gateway.insert("credentials", { user_id: id, password_hash: await bcrypt.hash(password, BCRYPT_COST) });
    return { ok: true, doctor };
  }

  async verify(email: string, password: string): Promise<Doctor | null> {
    const profile = await this.findByEmail(email);
    if (!profile) return null;
    const credential = await selectOne(this.gateway, "credentials", { user_id: profile.id });
    if (!credential || !(await bcrypt.compare(password, credential.password_hash))) return null;
    return toDoctor(profile);
  }
}

export interface SupabaseAuthSettings extends SupabaseSettings {
  anonKey: string | null;
}

export class SupabaseAuthProvider extends ProfileDirectory implements AuthProvider {
  private readonly settings: SupabaseAuthSettings;

  constructor(gateway: Gateway, settings: SupabaseAuthSettings) {
    super(gateway);
    this.settings = settings;
  }

  async register(email: string, fullName: string, password: string): Promise<RegisterResult> {
    const normalized = normalizeEmail(email);
    const problem = passwordProblem(password);
    if (problem) return { ok: false, error: problem };
    const display = fullName.trim() || normalized.split("@")[0];
    const client = createSupabaseClient(this.settings);
    const { data, error } = await client.auth.admin.createUser({
      email: normalized,
      password,
      email_confirm: true,
      user_metadata: { full_name: display },
    });
    if (error || !data.user) {
      const exists = /already|registered|exists/i.test(error?.message ?? "");
      return { ok: false, error: exists ? DUPLICATE_EMAIL : (error?.message ?? "Could not create the account.") };
    }
    const doctor = await createProfile(this.gateway, { id: data.user.id, email: normalized, fullName: display });
    if (!doctor) return { ok: false, error: DUPLICATE_EMAIL };
    return { ok: true, doctor };
  }

  async verify(email: string, password: string): Promise<Doctor | null> {
    const key = this.settings.anonKey ?? this.settings.serviceRoleKey;
    const client = createClient(this.settings.url, key, { auth: { persistSession: false, autoRefreshToken: false } });
    const { data, error } = await client.auth.signInWithPassword({ email: normalizeEmail(email), password });
    if (error || !data.user) return null;
    return this.getById(data.user.id);
  }
}
