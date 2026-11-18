/**
 * Balanced auto-assignment of sessions to raters.
 *
 * Every session needs REQUIRED_RATERS_PER_SESSION independent raters. Slots
 * are filled greedily, always giving the next slot to the rater with the
 * fewest assignments so far (existing ones included) who is not already on
 * that session. Ties break by the order of `raterIds`, so the plan is
 * deterministic. With equal starting loads this keeps the busiest and the
 * quietest rater within one assignment of each other.
 */
export const REQUIRED_RATERS_PER_SESSION = 2;

export interface AssignableSession {
  sessionId: string;
  /** Rater ids already assigned to this session. */
  assigned: string[];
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

export function planAutoAssignments(
  sessions: AssignableSession[],
  raterIds: string[],
  perSession: number = REQUIRED_RATERS_PER_SESSION,
): AssignmentPlan {
  const loads = currentLoads(sessions, raterIds);
  const assignments: PlannedAssignment[] = [];
  const shortfalls: AssignmentPlan["shortfalls"] = [];

  for (const session of sessions) {
    const onSession = new Set(session.assigned);
    let missing = Math.max(0, perSession - onSession.size);
    while (missing > 0) {
      const raterId = leastLoadedEligible(raterIds, loads, onSession);
      if (raterId === null) break;
      assignments.push({ sessionId: session.sessionId, raterId });
      onSession.add(raterId);
      loads.set(raterId, (loads.get(raterId) ?? 0) + 1);
      missing -= 1;
    }
    if (missing > 0) shortfalls.push({ sessionId: session.sessionId, missing });
  }
  return { assignments, shortfalls };
}
