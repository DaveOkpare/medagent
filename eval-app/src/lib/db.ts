/**
 * SQLite connection, schema and first-run seed. Zero external infrastructure:
 * the database is a single file at EVAL_DB_PATH (default ./data/review.db).
 *
 * The SQL is deliberately portable so it can move to Postgres later without a
 * rewrite: standard types (TEXT / INTEGER), CHECK and FOREIGN KEY constraints,
 * `INSERT ... ON CONFLICT`, ISO-8601 timestamps stored as TEXT, booleans as
 * 0/1 integers, JSON documents as TEXT. Only this module and the two repo
 * modules touch SQL; the `?` placeholders and the synchronous driver are the
 * pieces to swap.
 *
 * Vercel serverless filesystems are not persistent, so a hosted deployment
 * needs a networked database (DATABASE_URL Postgres or Turso) -- not
 * implemented yet; see README.md.
 *
 * The handle is pinned to `globalThis`: Next.js dev compiles each route as its
 * own entry, so a plain module-level singleton can be instantiated several
 * times in one process (see the note this replaced in the old in-memory
 * stores).
 */
import { mkdirSync } from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { SEED_SESSIONS } from "./seed-data";

export type Db = Database.Database;

const DEFAULT_DB_PATH = "./data/review.db";
const BUSY_TIMEOUT_MS = 5000;

const SCHEMA = `
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  rater_id TEXT NOT NULL UNIQUE,
  email TEXT NOT NULL UNIQUE,
  full_name TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  is_admin INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contributions (
  user_id TEXT PRIMARY KEY REFERENCES users(id),
  sessions_verified INTEGER NOT NULL DEFAULT 0,
  turns_edited INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS session_verifications (
  user_id TEXT NOT NULL REFERENCES users(id),
  session_id TEXT NOT NULL,
  PRIMARY KEY (user_id, session_id)
);

CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY,
  scenario_id TEXT NOT NULL,
  patient_mrn TEXT NOT NULL,
  review_status TEXT NOT NULL,
  system_prompt TEXT,
  is_eval INTEGER NOT NULL DEFAULT 0,
  themes TEXT NOT NULL,
  rubrics TEXT,
  turns TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assignments (
  session_id TEXT NOT NULL REFERENCES sessions(session_id),
  user_id TEXT NOT NULL REFERENCES users(id),
  assigned_by TEXT REFERENCES users(id),
  assigned_at TEXT NOT NULL,
  PRIMARY KEY (session_id, user_id)
);

CREATE TABLE IF NOT EXISTS ratings (
  session_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  rater_id TEXT NOT NULL,
  criterion_id TEXT NOT NULL,
  side TEXT NOT NULL CHECK (side IN ('assistant', 'patient')),
  weight INTEGER NOT NULL,
  verdict TEXT NOT NULL CHECK (verdict IN ('met', 'not_met', 'na')),
  comment TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (session_id, user_id, criterion_id),
  FOREIGN KEY (session_id, user_id) REFERENCES assignments(session_id, user_id)
);

CREATE TABLE IF NOT EXISTS rater_submissions (
  session_id TEXT NOT NULL,
  user_id TEXT NOT NULL,
  rater_id TEXT NOT NULL,
  submitted_at TEXT NOT NULL,
  PRIMARY KEY (session_id, user_id),
  FOREIGN KEY (session_id, user_id) REFERENCES assignments(session_id, user_id)
);

CREATE TABLE IF NOT EXISTS custom_criteria (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(session_id),
  seq INTEGER NOT NULL,
  side TEXT NOT NULL CHECK (side IN ('assistant', 'patient')),
  weight INTEGER NOT NULL CHECK (weight BETWEEN -10 AND 10 AND weight <> 0),
  text TEXT NOT NULL,
  theme TEXT,
  user_id TEXT NOT NULL REFERENCES users(id),
  rater_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (session_id, seq)
);

CREATE TABLE IF NOT EXISTS custom_criterion_counters (
  session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
  last_seq INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_assignments_user ON assignments(user_id);
CREATE INDEX IF NOT EXISTS idx_ratings_session ON ratings(session_id);
`;

const globalForDb = globalThis as unknown as { __medagentDb?: Db };

function resolveDbPath(): string {
  return path.resolve(process.env.EVAL_DB_PATH || DEFAULT_DB_PATH);
}

function seedSessions(db: Db): void {
  const { count } = db.prepare("SELECT COUNT(*) AS count FROM sessions").get() as { count: number };
  if (count > 0) return;
  const insert = db.prepare(
    `INSERT INTO sessions
       (session_id, scenario_id, patient_mrn, review_status, system_prompt, is_eval, themes, rubrics, turns, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );
  const now = new Date().toISOString();
  db.transaction(() => {
    for (const s of Object.values(SEED_SESSIONS)) {
      insert.run(
        s.sessionId,
        s.scenarioId,
        s.patientMrn,
        s.reviewStatus,
        s.systemPrompt,
        s.isEval ? 1 : 0,
        JSON.stringify(s.themes),
        s.rubrics ? JSON.stringify(s.rubrics) : null,
        JSON.stringify(s.turns),
        now,
      );
    }
  })();
}

function openDatabase(): Db {
  const file = resolveDbPath();
  mkdirSync(path.dirname(file), { recursive: true });
  const db = new Database(file);
  db.pragma("journal_mode = WAL");
  db.pragma("foreign_keys = ON");
  db.pragma(`busy_timeout = ${BUSY_TIMEOUT_MS}`);
  db.exec(SCHEMA);
  seedSessions(db);
  return db;
}

export function getDb(): Db {
  return (globalForDb.__medagentDb ??= openDatabase());
}

export function nowIso(): string {
  return new Date().toISOString();
}
