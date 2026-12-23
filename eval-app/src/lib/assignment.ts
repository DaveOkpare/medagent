/**
 * Who is given which conversation.
 *
 * Every session needs REQUIRED_RATERS_PER_SESSION independent raters, but
 * coverage comes first: every session gets a first rater before any session
 * gets a second, so no record waits unseen while another is double-checked.
 * Within a round the next slot goes to the rater with the fewest assignments
 * so far (existing ones included) who is not already on that session. Ties
 * break by the order of `raterIds`, so the plan is deterministic.
 *
 * Evaluation conversations are the default work. Training conversations are
 * only offered once every evaluation conversation has been scored by
 * REQUIRED_RATERS_PER_SESSION raters (see `isTrainingOpen`).
 */
export const REQUIRED_RATERS_PER_SESSION = 2;

/** The cohort labels the exporter writes: `eval` is the evaluation set, `main` the training set. */
export const EVAL_COHORT = "eval";
export const TRAIN_COHORT = "main";

/** Unfinished conversations one doctor may hold at a time, so nobody hoards records. */
export const MAX_OPEN_ASSIGNMENTS = 3;

export interface AssignableSession {
  sessionId: string;
  /** Rater ids already assigned to this session. */
  assigned: string[];
}

export interface CohortSession extends AssignableSession {
  cohort: string;
  /** Rater ids that have submitted their review of this session. */
  submitted: string[];
}

export interface PlannedAssignment {
  sessionId: string;
  raterId: string;
}

export interface AssignmentPlan {
  assignments: PlannedAssignment[];
  /** Sessions that could not reach the required count (too few raters). */
  shortfalls: { sessionId: string; missing: number }[];
}

function currentLoads(sessions: AssignableSession[], raterIds: string[]): Map<string, number> {
  const loads = new Map<string, number>(raterIds.map((id) => [id, 0]));
  for (const session of sessions) {
    for (const raterId of session.assigned) {
      if (loads.has(raterId)) loads.set(raterId, (loads.get(raterId) ?? 0) + 1);
    }
  }
  return loads;
}

function leastLoadedEligible(
  raterIds: string[],
  loads: Map<string, number>,
  alreadyOnSession: Set<string>,
): string | null {
  let best: string | null = null;
  for (const raterId of raterIds) {
    if (alreadyOnSession.has(raterId)) continue;
    if (best === null || (loads.get(raterId) ?? 0) < (loads.get(best) ?? 0)) best = raterId;
  }
  return best;
}

function pendingSlots(assignedCount: number, perSession: number): number {
  return Math.max(0, perSession - assignedCount);
}

function fillRound(
  sessions: AssignableSession[],
  raters: { ids: string[]; loads: Map<string, number> },
  roundSize: number,
): PlannedAssignment[] {
  const planned: PlannedAssignment[] = [];
  for (const session of sessions) {
    const onSession = new Set(session.assigned);
    if (onSession.size >= roundSize) continue;
    const raterId = leastLoadedEligible(raters.ids, raters.loads, onSession);
    if (raterId === null) continue;
    planned.push({ sessionId: session.sessionId, raterId });
    session.assigned = [...session.assigned, raterId];
    raters.loads.set(raterId, (raters.loads.get(raterId) ?? 0) + 1);
  }
  return planned;
}

/**
 * Fills every session up to `perSession` raters, one round at a time: all
 * first raters, then all second raters.
 *
 * Args:
 *   sessions: The sessions to fill, with who is on each already.
 *   raterIds: Raters that may be assigned, in tie-break order.
 *   perSession: Raters wanted on each session.
 */
export function planAutoAssignments(
  sessions: AssignableSession[],
  raterIds: string[],
  perSession: number = REQUIRED_RATERS_PER_SESSION,
): AssignmentPlan {
  const raters = { ids: raterIds, loads: currentLoads(sessions, raterIds) };
  const working = sessions.map((session) => ({ ...session }));
  const assignments: PlannedAssignment[] = [];
  for (let roundSize = 1; roundSize <= perSession; roundSize += 1) {
    assignments.push(...fillRound(working, raters, roundSize));
  }
  const shortfalls = working
    .map((session) => ({ sessionId: session.sessionId, missing: pendingSlots(session.assigned.length, perSession) }))
    .filter((entry) => entry.missing > 0);
  return { assignments, shortfalls };
}

/** True once every evaluation session has been submitted by enough raters; with none to score, it is open. */
export function isTrainingOpen(sessions: CohortSession[]): boolean {
  return sessions
    .filter((session) => session.cohort === EVAL_COHORT)
    .every((session) => session.submitted.length >= REQUIRED_RATERS_PER_SESSION);
}

function coverageRank(session: CohortSession): number {
  if (session.assigned.length === 0) return 0;
  return session.submitted.length > 0 ? 1 : 2;
}

/**
 * The session a rater should take next, from sessions of one cohort.
 *
 * Unclaimed sessions come first. Only when none is left does a second rater
 * join a session, and then one a first rater has already scored comes before
 * one that is merely claimed. Sessions the rater is already on, or that are
 * full, are skipped.
 *
 * Returns:
 *   The session id, or `null` when nothing is left for this rater.
 */
export function pickNextSession(sessions: CohortSession[], raterId: string): string | null {
  const open = sessions.filter(
    (session) => !session.assigned.includes(raterId) && session.assigned.length < REQUIRED_RATERS_PER_SESSION,
  );
  const ranked = [...open].sort((a, b) => coverageRank(a) - coverageRank(b) || a.sessionId.localeCompare(b.sessionId));
  return ranked[0]?.sessionId ?? null;
}
