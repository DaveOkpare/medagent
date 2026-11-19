/**
 * Who rates what: the rater's queue, the admin overview, and manual and
 * automatic assignment. Every session needs exactly two independent raters.
 */
import { listDoctors } from "./auth";
import { planAutoAssignments, REQUIRED_RATERS_PER_SESSION } from "./assignment";
import { getDb, nowIso } from "./db";
import { getSession, getSessionTopics, listSessions } from "./repo";
import { PATIENTS } from "./seed-data";
import { allCriteriaForSession } from "./criteria-repo";
import { ReviewError } from "./review-shared";
import type { AdminSessionRow, AssigneeSummary, QueueItem, RaterAccount, RaterStatus } from "./types";

interface AssigneeRow {
  session_id: string;
  user_id: string;
  rater_id: string;
  full_name: string;
  rated_count: number;
  submitted_at: string | null;
}

function statusOf(ratedCount: number, submittedAt: string | null): RaterStatus {
  if (submittedAt) return "submitted";
  return ratedCount > 0 ? "in_progress" : "not_started";
}

function listAssigneeRows(): AssigneeRow[] {
  return getDb()
    .prepare(
      `SELECT a.session_id, a.user_id, u.rater_id, u.full_name,
              (SELECT COUNT(*) FROM ratings r WHERE r.session_id = a.session_id AND r.user_id = a.user_id) AS rated_count,
              (SELECT s.submitted_at FROM rater_submissions s WHERE s.session_id = a.session_id AND s.user_id = a.user_id) AS submitted_at
       FROM assignments a JOIN users u ON u.id = a.user_id
       ORDER BY a.session_id, u.rater_id`,
    )
    .all() as AssigneeRow[];
}

function toAssignee(row: AssigneeRow): AssigneeSummary {
  return {
    userId: row.user_id,
    raterId: row.rater_id,
    fullName: row.full_name,
    status: statusOf(row.rated_count, row.submitted_at),
    ratedCount: row.rated_count,
    submittedAt: row.submitted_at,
  };
}

/** Everything assigned to this rater, finished or not. A rater never sees
 * sessions assigned only to someone else. */
export async function listQueue(userId: string): Promise<QueueItem[]> {
  const items: QueueItem[] = [];
  for (const row of listAssigneeRows().filter((r) => r.user_id === userId)) {
    const session = getSession(row.session_id);
    if (!session) continue;
    const patient = PATIENTS[session.patientMrn];
    items.push({
      sessionId: session.sessionId,
      mrnNo: patient.mrnNo,
      patientName: patient.name,
      patientAge: patient.age,
      patientSex: patient.sex,
      language: patient.language,
      topics: getSessionTopics(session.sessionId),
      turnCount: session.turns.length,
      raterStatus: statusOf(row.rated_count, row.submitted_at),
      ratedCount: row.rated_count,
      criteriaCount: allCriteriaForSession(session, { kind: "none" }).length,
      isEval: session.isEval,
    });
  }
  return items;
}

export async function listAdminSessions(): Promise<AdminSessionRow[]> {
  const assignees = listAssigneeRows();
  return listSessions().map((session) => {
    const mine = assignees.filter((r) => r.session_id === session.sessionId).map(toAssignee);
    return {
      sessionId: session.sessionId,
      mrnNo: session.patientMrn,
      patientName: PATIENTS[session.patientMrn].name,
      criteriaCount: allCriteriaForSession(session, { kind: "none" }).length,
      assignees: mine,
      isDoubleRated:
        mine.length === REQUIRED_RATERS_PER_SESSION && mine.every((a) => a.status === "submitted"),
    };
  });
}

export async function listRaterAccounts(): Promise<RaterAccount[]> {
  const assignees = listAssigneeRows();
  return listDoctors().map((doctor) => ({
    userId: doctor.id,
    raterId: doctor.raterId,
    fullName: doctor.fullName,
    isAdmin: doctor.isAdmin,
    assignedCount: assignees.filter((r) => r.user_id === doctor.id).length,
  }));
}

function countAssignees(sessionId: string): number {
  const { count } = getDb()
    .prepare("SELECT COUNT(*) AS count FROM assignments WHERE session_id = ?")
    .get(sessionId) as { count: number };
  return count;
}

function insertAssignment(sessionId: string, userId: string, adminId: string): void {
  getDb()
    .prepare("INSERT INTO assignments (session_id, user_id, assigned_by, assigned_at) VALUES (?, ?, ?, ?)")
    .run(sessionId, userId, adminId, nowIso());
}

export async function assignRater(sessionId: string, userId: string, adminId: string): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    if (!getSession(sessionId)) throw new ReviewError(404, "Session not found.");
    if (!db.prepare("SELECT 1 FROM users WHERE id = ?").get(userId)) throw new ReviewError(404, "Rater not found.");
    if (db.prepare("SELECT 1 FROM assignments WHERE session_id = ? AND user_id = ?").get(sessionId, userId)) {
      throw new ReviewError(409, "That rater is already assigned to this session.");
    }
    if (countAssignees(sessionId) >= REQUIRED_RATERS_PER_SESSION) {
      throw new ReviewError(409, `This session already has ${REQUIRED_RATERS_PER_SESSION} raters.`);
    }
    insertAssignment(sessionId, userId, adminId);
  })();
}

/** Only an assignment with no ratings and no submission can be withdrawn, so
 * a rater's work is never silently discarded. */
export async function unassignRater(sessionId: string, userId: string): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    const started = db
      .prepare("SELECT 1 FROM ratings WHERE session_id = ? AND user_id = ? LIMIT 1")
      .get(sessionId, userId);
    if (started || db.prepare("SELECT 1 FROM rater_submissions WHERE session_id = ? AND user_id = ?").get(sessionId, userId)) {
      throw new ReviewError(409, "That rater has already started this session and cannot be unassigned.");
    }
    const removed = db.prepare("DELETE FROM assignments WHERE session_id = ? AND user_id = ?").run(sessionId, userId);
    if (removed.changes === 0) throw new ReviewError(404, "That rater is not assigned to this session.");
  })();
}

export interface AutoAssignResult {
  created: number;
  shortfalls: { sessionId: string; missing: number }[];
}

/** Fills every session up to two raters, balancing load across non-admin
 * accounts (admins stay out of the pool; assign an admin manually if needed). */
export async function autoAssign(adminId: string): Promise<AutoAssignResult> {
  const db = getDb();
  return db.transaction((): AutoAssignResult => {
    const pool = listDoctors().filter((d) => !d.isAdmin).map((d) => d.id);
    const assignedBySession = new Map<string, string[]>();
    for (const row of listAssigneeRows()) {
      assignedBySession.set(row.session_id, [...(assignedBySession.get(row.session_id) ?? []), row.user_id]);
    }
    const sessions = listSessions().map((s) => ({
      sessionId: s.sessionId,
      assigned: assignedBySession.get(s.sessionId) ?? [],
    }));
    const plan = planAutoAssignments(sessions, pool);
    for (const { sessionId, raterId } of plan.assignments) insertAssignment(sessionId, raterId, adminId);
    return { created: plan.assignments.length, shortfalls: plan.shortfalls };
  })();
}
