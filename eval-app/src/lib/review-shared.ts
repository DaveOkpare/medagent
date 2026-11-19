/**
 * Small helpers shared by the assignment and rating repositories.
 */
import { getDb } from "./db";
import { getSession } from "./repo";
import { criteriaForThemes } from "./rubrics-data";
import type { ChatSession, SessionCriterion } from "./types";

/** A failure the API layer should report with a specific HTTP status. */
export class ReviewError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const criteriaByThemes = new Map<string, SessionCriterion[]>();

/** The generic + theme criteria that apply to this session. Cached: the
 * libraries are static for the life of the process. */
export function criteriaForSession(session: ChatSession): SessionCriterion[] {
  const key = JSON.stringify(session.themes);
  let criteria = criteriaByThemes.get(key);
  if (!criteria) {
    criteria = criteriaForThemes(session.themes);
    criteriaByThemes.set(key, criteria);
  }
  return criteria;
}

/** The session, or a 404 / 403 if it is missing or not assigned to the user. */
export function requireAssignedSession(sessionId: string, userId: string): ChatSession {
  const session = getSession(sessionId);
  if (!session) throw new ReviewError(404, "Session not found.");
  if (!isAssigned(sessionId, userId)) throw new ReviewError(403, "This session is not assigned to you.");
  return session;
}

export function isAssigned(sessionId: string, userId: string): boolean {
  const row = getDb()
    .prepare("SELECT 1 FROM assignments WHERE session_id = ? AND user_id = ?")
    .get(sessionId, userId);
  return row !== undefined;
}

/** When this rater submitted their review, or null if they have not. */
export function getSubmittedAt(sessionId: string, userId: string): string | null {
  const row = getDb()
    .prepare("SELECT submitted_at FROM rater_submissions WHERE session_id = ? AND user_id = ?")
    .get(sessionId, userId) as { submitted_at: string } | undefined;
  return row?.submitted_at ?? null;
}
