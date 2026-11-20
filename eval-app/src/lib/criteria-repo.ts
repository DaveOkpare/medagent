/**
 * Criteria a clinician adds to a session during review, and the full criteria
 * list (corpus plus additions) every other module scores against. Additions
 * belong to the session, so both raters of it mark the same list.
 */
import { appendCustomCriteria, checkCanAdd, checkCanModify, customCriterionId, toSessionCriterion, validateCustomCriterionInput } from "./custom-criteria";
import type { CriteriaViewer, CustomCriterionInput, CustomCriterionRow, Permission } from "./custom-criteria";
import { getDb, nowIso } from "./db";
import type { ClinicianCriterionInfo } from "./export-rows";
import { criteriaForSession, getSubmittedAt, ReviewError, requireAssignedSession } from "./review-shared";
import type { ChatSession, SessionCriterion } from "./types";

interface StoredCriterion {
  id: string;
  session_id: string;
  seq: number;
  side: CustomCriterionRow["side"];
  weight: number;
  text: string;
  theme: string | null;
  user_id: string;
  rater_id: string;
  created_at: string;
}

function toRow(stored: StoredCriterion): CustomCriterionRow {
  return {
    id: stored.id,
    text: stored.text,
    side: stored.side,
    weight: stored.weight,
    theme: stored.theme,
    userId: stored.user_id,
    raterId: stored.rater_id,
    createdAt: stored.created_at,
  };
}

function readStored(sessionId: string): StoredCriterion[] {
  return getDb()
    .prepare("SELECT * FROM custom_criteria WHERE session_id = ? ORDER BY seq")
    .all(sessionId) as StoredCriterion[];
}

function readOwnStored(sessionId: string, criterionId: string): StoredCriterion {
  const stored = getDb()
    .prepare("SELECT * FROM custom_criteria WHERE session_id = ? AND id = ?")
    .get(sessionId, criterionId) as StoredCriterion | undefined;
  if (!stored) throw new ReviewError(404, "Criterion not found.");
  return stored;
}

/** Distinct raters who have rated each criterion of the session, by criterion id. */
function ratersByCriterion(sessionId: string): Map<string, Set<string>> {
  const rows = getDb()
    .prepare(
      `SELECT DISTINCT r.criterion_id, r.user_id FROM ratings r
       JOIN custom_criteria c ON c.id = r.criterion_id WHERE r.session_id = ?`,
    )
    .all(sessionId) as { criterion_id: string; user_id: string }[];
  const raters = new Map<string, Set<string>>();
  for (const { criterion_id, user_id } of rows) {
    raters.set(criterion_id, (raters.get(criterion_id) ?? new Set()).add(user_id));
  }
  return raters;
}

function countOtherRaters(raters: Map<string, Set<string>>, criterionId: string, userId: string): number {
  return [...(raters.get(criterionId) ?? [])].filter((id) => id !== userId).length;
}

function submittedFor(sessionId: string, viewer: CriteriaViewer): boolean {
  return viewer.kind === "rater" && getSubmittedAt(sessionId, viewer.userId) !== null;
}

function customCriteria(sessionId: string, viewer: CriteriaViewer): SessionCriterion[] {
  const raters = ratersByCriterion(sessionId);
  const viewerHasSubmitted = submittedFor(sessionId, viewer);
  return readStored(sessionId).map((stored) => {
    const otherRatersWhoRated = viewer.kind === "rater" ? countOtherRaters(raters, stored.id, viewer.userId) : 0;
    return toSessionCriterion(toRow(stored), viewer, { otherRatersWhoRated, viewerHasSubmitted });
  });
}

/** Every criterion the session is marked against: corpus, then additions.
 * Only an admin viewer sees who authored an addition. */
export function allCriteriaForSession(session: ChatSession, viewer: CriteriaViewer): SessionCriterion[] {
  return appendCustomCriteria(criteriaForSession(session), customCriteria(session.sessionId, viewer));
}

function requirePermission(permission: Permission): void {
  if (!permission.ok) throw new ReviewError(permission.status, permission.reason);
}

function validatedInput(body: Record<string, unknown>, session: ChatSession): CustomCriterionInput {
  const result = validateCustomCriterionInput(body, session.themes);
  if (!result.ok) throw new ReviewError(400, result.error);
  return result.value;
}

function nextSequence(sessionId: string): number {
  const db = getDb();
  db.prepare(
    `INSERT INTO custom_criterion_counters (session_id, last_seq) VALUES (?, 1)
     ON CONFLICT (session_id) DO UPDATE SET last_seq = last_seq + 1`,
  ).run(sessionId);
  const { last_seq } = db
    .prepare("SELECT last_seq FROM custom_criterion_counters WHERE session_id = ?")
    .get(sessionId) as { last_seq: number };
  return last_seq;
}

function findCriterion(session: ChatSession, criterionId: string, userId: string): SessionCriterion {
  const found = allCriteriaForSession(session, { kind: "rater", userId }).find((c) => c.id === criterionId);
  if (!found) throw new ReviewError(404, "Criterion not found.");
  return found;
}

/** Adds a criterion to a session assigned to the rater and returns it. */
export async function addCustomCriterion(
  sessionId: string,
  userId: string,
  body: Record<string, unknown>,
): Promise<SessionCriterion> {
  const db = getDb();
  return db.transaction((): SessionCriterion => {
    const session = requireAssignedSession(sessionId, userId);
    const input = validatedInput(body, session);
    const { submitted } = db
      .prepare("SELECT COUNT(*) AS submitted FROM rater_submissions WHERE session_id = ?")
      .get(sessionId) as { submitted: number };
    const { own } = db
      .prepare("SELECT COUNT(*) AS own FROM custom_criteria WHERE session_id = ? AND user_id = ?")
      .get(sessionId, userId) as { own: number };
    requirePermission(checkCanAdd({ submittedRaterCount: submitted, ownCriteriaCount: own }));
    const { rater_id } = db.prepare("SELECT rater_id FROM users WHERE id = ?").get(userId) as { rater_id: string };
    const sequence = nextSequence(sessionId);
    const id = customCriterionId(sessionId, sequence);
    const now = nowIso();
    db.prepare(
      `INSERT INTO custom_criteria
         (id, session_id, seq, side, weight, text, theme, user_id, rater_id, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(id, sessionId, sequence, input.side, input.weight, input.text, input.theme, userId, rater_id, now, now);
    return findCriterion(session, id, userId);
  })();
}

function requireModifiable(session: ChatSession, criterionId: string, userId: string): void {
  const stored = readOwnStored(session.sessionId, criterionId);
  const raters = ratersByCriterion(session.sessionId);
  requirePermission(
    checkCanModify({
      authorUserId: stored.user_id,
      viewerUserId: userId,
      otherRatersWhoRated: countOtherRaters(raters, criterionId, userId),
      viewerHasSubmitted: getSubmittedAt(session.sessionId, userId) !== null,
    }),
  );
}

/** Rewrites a criterion the rater added, while it is still unrated by others.
 * The author's own rating keeps its verdict but takes the new side and weight. */
export async function updateCustomCriterion(
  sessionId: string,
  criterionId: string,
  userId: string,
  body: Record<string, unknown>,
): Promise<SessionCriterion> {
  const db = getDb();
  return db.transaction((): SessionCriterion => {
    const session = requireAssignedSession(sessionId, userId);
    requireModifiable(session, criterionId, userId);
    const input = validatedInput(body, session);
    db.prepare(
      "UPDATE custom_criteria SET side = ?, weight = ?, text = ?, theme = ?, updated_at = ? WHERE id = ?",
    ).run(input.side, input.weight, input.text, input.theme, nowIso(), criterionId);
    db.prepare("UPDATE ratings SET side = ?, weight = ? WHERE session_id = ? AND criterion_id = ?").run(
      input.side,
      input.weight,
      sessionId,
      criterionId,
    );
    return findCriterion(session, criterionId, userId);
  })();
}

/** Removes a criterion the rater added, with the rater's own rating of it. */
export async function deleteCustomCriterion(sessionId: string, criterionId: string, userId: string): Promise<void> {
  const db = getDb();
  db.transaction(() => {
    const session = requireAssignedSession(sessionId, userId);
    requireModifiable(session, criterionId, userId);
    db.prepare("DELETE FROM ratings WHERE session_id = ? AND criterion_id = ?").run(sessionId, criterionId);
    db.prepare("DELETE FROM custom_criteria WHERE id = ?").run(criterionId);
  })();
}

/** Criterion id -> author's rater id and wording, for every addition in the database. */
export function listClinicianCriteria(): Map<string, ClinicianCriterionInfo> {
  const rows = getDb().prepare("SELECT id, rater_id, text FROM custom_criteria").all() as {
    id: string;
    rater_id: string;
    text: string;
  }[];
  return new Map(rows.map((row) => [row.id, { authorRaterId: row.rater_id, text: row.text }]));
}
