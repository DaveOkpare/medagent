/**
 * Who rates what: a rater's queue, the admin overview, and manual and
 * automatic assignment. Every conversation needs exactly two independent raters.
 */
import { planAutoAssignments, REQUIRED_RATERS_PER_SESSION } from "./assignment.ts";
import { listConversationSummaries } from "./corpus.ts";
import { ReviewError } from "./review-error.ts";
import { isEngineerOnly } from "./turn-criteria.ts";
import type { Gateway } from "./store/gateway.ts";
import type { AssignmentRow, ConversationSummaryRow, ProfileRow, SubmissionRow, TurnRatingRow } from "./store/rows.ts";
import type { Doctor } from "./types.ts";

export type RaterStatus = "not_started" | "in_progress" | "submitted";

export interface AssigneeSummary {
  userId: string;
  raterId: string;
  fullName: string;
  status: RaterStatus;
  ratedCount: number;
  submittedAt: string | null;
}

export interface QueueItem {
  sessionKey: string;
  patientId: string;
  patientName: string;
  patientAge: number | null;
  patientSex: string | null;
  turnCount: number;
  segmentCount: number;
  topics: string[];
  isFixture: boolean;
  raterStatus: RaterStatus;
  ratedCount: number;
  criteriaCount: number;
}

export interface AdminSessionRow {
  sessionKey: string;
  patientId: string;
  patientName: string;
  turnCount: number;
  isFixture: boolean;
  assignees: AssigneeSummary[];
  isDoubleRated: boolean;
}

export interface RaterAccount {
  userId: string;
  raterId: string;
  fullName: string;
  role: string;
  isAdmin: boolean;
  assignedCount: number;
}

function statusOf(ratedCount: number, submittedAt: string | null): RaterStatus {
  if (submittedAt) return "submitted";
  return ratedCount > 0 ? "in_progress" : "not_started";
}

interface Snapshot {
  assignments: AssignmentRow[];
  ratings: Pick<TurnRatingRow, "session_key" | "user_id">[];
  submissions: SubmissionRow[];
  profiles: ProfileRow[];
}

async function snapshot(gateway: Gateway): Promise<Snapshot> {
  const [assignments, ratings, submissions, profiles] = await Promise.all([
    gateway.select("assignments"),
    gateway.select("turn_ratings", {}, { columns: ["session_key", "user_id"] }),
    gateway.select("submissions"),
    gateway.select("profiles", {}, { orderBy: [["rater_id", "asc"]] }),
  ]);
  return { assignments, ratings, submissions, profiles };
}

function assigneesOf(data: Snapshot, sessionKey: string): AssigneeSummary[] {
  return data.assignments
    .filter((assignment) => assignment.session_key === sessionKey)
    .map((assignment) => {
      const profile = data.profiles.find((candidate) => candidate.id === assignment.user_id);
      const ratedCount = data.ratings.filter((r) => r.session_key === sessionKey && r.user_id === assignment.user_id).length;
      const submittedAt =
        data.submissions.find((s) => s.session_key === sessionKey && s.user_id === assignment.user_id)?.submitted_at ?? null;
      return {
        userId: assignment.user_id,
        raterId: profile?.rater_id ?? "?",
        fullName: profile?.full_name ?? "Unknown",
        status: statusOf(ratedCount, submittedAt),
        ratedCount,
        submittedAt,
      };
    })
    .sort((a, b) => a.raterId.localeCompare(b.raterId));
}

function visibleVerdictCount(record: { turns: { rubric_verdicts: { criterion_id: string }[] }[] }, hidden: Set<string>): number {
  return record.turns.reduce((sum, turn) => sum + turn.rubric_verdicts.filter((v) => !hidden.has(v.criterion_id)).length, 0);
}

function hiddenCriterionIds(record: { segments: { rubric: { ai_agent: { id: string; category: string }[]; user_agent: { id: string; category: string }[] } }[] }): Set<string> {
  const hidden = new Set<string>();
  for (const segment of record.segments) {
    for (const criterion of [...segment.rubric.ai_agent, ...segment.rubric.user_agent]) {
      if (isEngineerOnly(criterion.category)) hidden.add(criterion.id);
    }
  }
  return hidden;
}

export async function listQueue(gateway: Gateway, doctor: Doctor): Promise<QueueItem[]> {
  const data = await snapshot(gateway);
  const mine = data.assignments.filter((a) => a.user_id === doctor.id).map((a) => a.session_key);
  if (mine.length === 0) return [];
  const [rows, patients] = await Promise.all([
    gateway.select("conversations", { session_key: mine }),
    gateway.select("patients", { patient_id: [...new Set(mine.map((key) => key.split("_")[0]))] }, { columns: ["patient_id", "name", "age", "sex"] }),
  ]);
  return rows.map((row) => {
    const patient = patients.find((p) => p.patient_id === row.patient_id);
    const me = assigneesOf(data, row.session_key).find((a) => a.userId === doctor.id);
    const hidden = doctor.isEngineer ? new Set<string>() : hiddenCriterionIds(row.record);
    return {
      sessionKey: row.session_key,
      patientId: row.patient_id,
      patientName: patient?.name ?? row.patient_id,
      patientAge: patient?.age ?? null,
      patientSex: patient?.sex ?? null,
      turnCount: row.turn_count,
      segmentCount: row.segment_count,
      topics: row.record.segments.map((s) => s.discussion_type ?? s.segment_id),
      isFixture: row.is_fixture,
      raterStatus: me?.status ?? "not_started",
      ratedCount: me?.ratedCount ?? 0,
      criteriaCount: visibleVerdictCount(row.record, hidden),
    };
  });
}

export async function listAdminSessions(gateway: Gateway): Promise<AdminSessionRow[]> {
  const [data, summaries, patients] = await Promise.all([
    snapshot(gateway),
    listConversationSummaries(gateway),
    gateway.select("patients", {}, { columns: ["patient_id", "name"] }),
  ]);
  return summaries.map((summary: ConversationSummaryRow) => {
    const assignees = assigneesOf(data, summary.session_key);
    return {
      sessionKey: summary.session_key,
      patientId: summary.patient_id,
      patientName: patients.find((p) => p.patient_id === summary.patient_id)?.name ?? summary.patient_id,
      turnCount: summary.turn_count,
      isFixture: summary.is_fixture,
      assignees,
      isDoubleRated: assignees.length === REQUIRED_RATERS_PER_SESSION && assignees.every((a) => a.status === "submitted"),
    };
  });
}

export async function listRaterAccounts(gateway: Gateway): Promise<RaterAccount[]> {
  const data = await snapshot(gateway);
  return data.profiles.map((profile) => ({
    userId: profile.id,
    raterId: profile.rater_id,
    fullName: profile.full_name,
    role: profile.role,
    isAdmin: profile.role === "admin",
    assignedCount: data.assignments.filter((a) => a.user_id === profile.id).length,
  }));
}

export async function assignRater(gateway: Gateway, sessionKey: string, userId: string, adminId: string): Promise<void> {
  if ((await gateway.count("conversations", { session_key: sessionKey })) === 0) throw new ReviewError(404, "Conversation not found.");
  if ((await gateway.count("profiles", { id: userId })) === 0) throw new ReviewError(404, "Rater not found.");
  if ((await gateway.count("assignments", { session_key: sessionKey, user_id: userId })) > 0) {
    throw new ReviewError(409, "That rater is already assigned to this conversation.");
  }
  if ((await gateway.count("assignments", { session_key: sessionKey })) >= REQUIRED_RATERS_PER_SESSION) {
    throw new ReviewError(409, `This conversation already has ${REQUIRED_RATERS_PER_SESSION} raters.`);
  }
  await gateway.insert("assignments", {
    session_key: sessionKey,
    user_id: userId,
    assigned_by: adminId,
    assigned_at: new Date().toISOString(),
  });
}

/** Only an assignment with no ratings and no submission can be withdrawn, so a rater's work is never silently discarded. */
export async function unassignRater(gateway: Gateway, sessionKey: string, userId: string): Promise<void> {
  const where = { session_key: sessionKey, user_id: userId };
  const started = (await gateway.count("turn_ratings", where)) + (await gateway.count("submissions", where));
  if (started > 0) throw new ReviewError(409, "That rater has already started this conversation and cannot be unassigned.");
  if ((await gateway.remove("assignments", where)) === 0) throw new ReviewError(404, "That rater is not assigned to this conversation.");
}

export interface AutoAssignResult {
  created: number;
  shortfalls: { sessionId: string; missing: number }[];
}

/** Fills every conversation up to two raters, balancing load across non-admin accounts. */
export async function autoAssign(gateway: Gateway, adminId: string): Promise<AutoAssignResult> {
  const [data, summaries] = await Promise.all([snapshot(gateway), listConversationSummaries(gateway)]);
  const pool = data.profiles.filter((p) => p.role !== "admin").map((p) => p.id);
  const sessions = summaries.map((s) => ({
    sessionId: s.session_key,
    assigned: data.assignments.filter((a) => a.session_key === s.session_key).map((a) => a.user_id),
  }));
  const plan = planAutoAssignments(sessions, pool);
  const now = new Date().toISOString();
  await gateway.insert(
    "assignments",
    plan.assignments.map(({ sessionId, raterId }) => ({ session_key: sessionId, user_id: raterId, assigned_by: adminId, assigned_at: now })),
  );
  return { created: plan.assignments.length, shortfalls: plan.shortfalls };
}
