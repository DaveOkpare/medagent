/**
 * Data repository seam for sessions, patients and EMR. Sessions live in the
 * SQLite database (seeded from seed-data.ts on first run); patients, EMR and
 * segment objectives are still read from the seed module. Assignments,
 * ratings and submissions are in review-repo.ts.
 *
 * Callers (pages, API routes, components) only see the async functions here,
 * so swapping the database underneath touches none of them.
 */
import { getDb, nowIso } from "./db";
import { EMR_FULL, OBJECTIVES, PATIENTS, toSummary } from "./seed-data";
import type {
  ChatSession,
  EncounterFull,
  EncounterSummary,
  Patient,
  ReviewBundle,
  SessionRubrics,
} from "./types";

interface SessionRow {
  session_id: string;
  scenario_id: string;
  patient_mrn: string;
  review_status: ChatSession["reviewStatus"];
  system_prompt: string | null;
  is_eval: number;
  themes: string;
  rubrics: string | null;
  turns: string;
}

const SESSION_COLUMNS =
  "session_id, scenario_id, patient_mrn, review_status, system_prompt, is_eval, themes, rubrics, turns";

function toSession(row: SessionRow): ChatSession {
  return {
    sessionId: row.session_id,
    scenarioId: row.scenario_id,
    patientMrn: row.patient_mrn,
    reviewStatus: row.review_status,
    systemPrompt: row.system_prompt,
    isEval: row.is_eval === 1,
    themes: JSON.parse(row.themes) as string[],
    rubrics: row.rubrics ? (JSON.parse(row.rubrics) as SessionRubrics) : null,
    turns: JSON.parse(row.turns) as ChatSession["turns"],
  };
}

export function getSession(sessionId: string): ChatSession | null {
  const row = getDb().prepare(`SELECT ${SESSION_COLUMNS} FROM sessions WHERE session_id = ?`).get(sessionId) as
    | SessionRow
    | undefined;
  return row ? toSession(row) : null;
}

export function listSessions(): ChatSession[] {
  const rows = getDb().prepare(`SELECT ${SESSION_COLUMNS} FROM sessions ORDER BY session_id`).all() as SessionRow[];
  return rows.map(toSession);
}

export async function getPatient(mrn: string): Promise<Patient | null> {
  return PATIENTS[mrn] ?? null;
}

export async function getEncounterSummaries(mrn: string): Promise<EncounterSummary[]> {
  const full = EMR_FULL[mrn] ?? [];
  return full.map((e) => toSummary(mrn, e));
}

export async function getFullEmr(mrn: string): Promise<EncounterFull[]> {
  return EMR_FULL[mrn] ?? [];
}

/** Topic labels (one per segment) shown in queues and tables. */
export function getSessionTopics(sessionId: string): string[] {
  return (OBJECTIVES[sessionId] ?? []).map((o) => o.specificConditionName);
}

export async function getReviewBundle(sessionId: string): Promise<ReviewBundle | null> {
  const session = getSession(sessionId);
  if (!session) return null;
  const patient = PATIENTS[session.patientMrn];
  const encounterSummaries = await getEncounterSummaries(session.patientMrn);
  const objectives = OBJECTIVES[sessionId] ?? [];
  return { session, patient, encounterSummaries, objectives };
}

export async function saveSession(
  sessionId: string,
  patch: Partial<Pick<ChatSession, "turns" | "reviewStatus" | "systemPrompt">>,
): Promise<ChatSession | null> {
  const existing = getSession(sessionId);
  if (!existing) return null;
  const updated: ChatSession = { ...existing, ...patch };
  getDb()
    .prepare(
      "UPDATE sessions SET turns = ?, review_status = ?, system_prompt = ?, updated_at = ? WHERE session_id = ?",
    )
    .run(JSON.stringify(updated.turns), updated.reviewStatus, updated.systemPrompt, nowIso(), sessionId);
  return updated;
}
