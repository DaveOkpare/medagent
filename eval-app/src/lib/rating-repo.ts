/**
 * Ratings, submissions, the admin-only comparison / agreement views and the
 * export rows.
 *
 * Blindness: a rater's own verdicts are the only ones a rater-facing function
 * ever returns. The other rater's verdicts reach nobody until both raters have
 * submitted, and then only admins (see getComparison / getAgreementSummary).
 */
import {
  isDisagreement,
  pooledAgreement,
  sessionAgreement,
  type AgreementResult,
} from "./agreement";
import type { CriteriaViewer } from "./custom-criteria";
import { getDb, nowIso } from "./db";
import type { RatingExportRow, ScoreExportRow, StoredRatingRow } from "./export-rows";
import { flagCriterionSources, scoreRowsFromRatings } from "./export-rows";
import { getSession, listSessions } from "./repo";
import { REQUIRED_RATERS_PER_SESSION } from "./assignment";
import { allCriteriaForSession, listClinicianCriteria } from "./criteria-repo";
import { getSubmittedAt, isAssigned, requireAssignedSession, ReviewError } from "./review-shared";
import { scoreVerdicts, type ScoreResult } from "./scoring";
import type { RatingEntry, SessionCriterion, Side, Verdict } from "./types";

const NO_VIEWER: CriteriaViewer = { kind: "none" };
const VERDICTS: Verdict[] = ["met", "not_met", "na"];
export const MAX_COMMENT_LENGTH = 2000;

interface RatingRow {
  criterion_id: string;
  verdict: Verdict;
  comment: string;
}

function isVerdict(value: unknown): value is Verdict {
  return typeof value === "string" && (VERDICTS as string[]).includes(value);
}

function readRatings(sessionId: string, userId: string): RatingEntry[] {
  const rows = getDb()
    .prepare("SELECT criterion_id, verdict, comment FROM ratings WHERE session_id = ? AND user_id = ?")
    .all(sessionId, userId) as RatingRow[];
  return rows.map((r) => ({ criterionId: r.criterion_id, verdict: r.verdict, comment: r.comment }));
}

/** The caller's own ratings only. */
export async function getOwnRatings(sessionId: string, userId: string): Promise<RatingEntry[]> {
  requireAssignedSession(sessionId, userId);
  return readRatings(sessionId, userId);
}

export interface RatingInput {
  sessionId: string;
  userId: string;
  criterionId: string;
  /** null clears the rating. */
  verdict: Verdict | null;
  comment: string;
}

/** Stores or clears one verdict. Refused for a session that is not assigned to
 * the rater, for a criterion that does not apply to it, and once the rater
 * has submitted. */
export async function saveRating(input: RatingInput): Promise<void> {
  const { sessionId, userId, criterionId, verdict, comment } = input;
  if (verdict !== null && !isVerdict(verdict)) throw new ReviewError(400, "Verdict must be met, not_met or na.");
  if (comment.length > MAX_COMMENT_LENGTH) {
    throw new ReviewError(400, `Comment is limited to ${MAX_COMMENT_LENGTH} characters.`);
  }
  const db = getDb();
  db.transaction(() => {
    const session = requireAssignedSession(sessionId, userId);
    if (getSubmittedAt(sessionId, userId)) throw new ReviewError(409, "You have already submitted this review.");
    const criterion = allCriteriaForSession(session, NO_VIEWER).find((c) => c.id === criterionId);
    if (!criterion) throw new ReviewError(400, "That criterion does not apply to this session.");
    if (verdict === null) {
      db.prepare("DELETE FROM ratings WHERE session_id = ? AND user_id = ? AND criterion_id = ?").run(
        sessionId,
        userId,
        criterionId,
      );
      return;
    }
    const { rater_id } = db.prepare("SELECT rater_id FROM users WHERE id = ?").get(userId) as { rater_id: string };
    const now = nowIso();
    db.prepare(
      `INSERT INTO ratings
         (session_id, user_id, rater_id, criterion_id, side, weight, verdict, comment, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT (session_id, user_id, criterion_id)
       DO UPDATE SET verdict = excluded.verdict, comment = excluded.comment, updated_at = excluded.updated_at`,
    ).run(sessionId, userId, rater_id, criterionId, criterion.side, criterion.weight, verdict, comment, now, now);
  })();
}

/** Completes the rater's review. Every applicable criterion must carry a
 * verdict; after this the review is locked and counts towards double rating. */
export async function submitReview(sessionId: string, userId: string): Promise<string> {
  const db = getDb();
  return db.transaction((): string => {
    const session = requireAssignedSession(sessionId, userId);
    if (getSubmittedAt(sessionId, userId)) throw new ReviewError(409, "You have already submitted this review.");
    const rated = new Set(readRatings(sessionId, userId).map((r) => r.criterionId));
    const unrated = allCriteriaForSession(session, NO_VIEWER).filter((c) => !rated.has(c.id)).length;
    if (unrated > 0) {
      throw new ReviewError(409, `${unrated} criteri${unrated === 1 ? "on is" : "a are"} still unrated.`);
    }
    const { rater_id } = db.prepare("SELECT rater_id FROM users WHERE id = ?").get(userId) as { rater_id: string };
    const submittedAt = nowIso();
    db.prepare("INSERT INTO rater_submissions (session_id, user_id, rater_id, submitted_at) VALUES (?, ?, ?, ?)").run(
      sessionId,
      userId,
      rater_id,
      submittedAt,
    );
    return submittedAt;
  })();
}

export interface ReviewState {
  criteria: SessionCriterion[];
  ratings: RatingEntry[];
  submittedAt: string | null;
}

/** What the review page needs for the signed-in rater; null if the session is
 * missing or not assigned to them. */
export async function getReviewState(sessionId: string, userId: string): Promise<ReviewState | null> {
  const session = getSession(sessionId);
  if (!session || !isAssigned(sessionId, userId)) return null;
  return {
    criteria: allCriteriaForSession(session, { kind: "rater", userId }),
    ratings: readRatings(sessionId, userId),
    submittedAt: getSubmittedAt(sessionId, userId),
  };
}

// ---------------------------------------------------------------------------
// Admin: comparison and agreement (double-rated sessions only)
// ---------------------------------------------------------------------------

export interface ComparisonRater {
  raterId: string;
  fullName: string;
  submittedAt: string;
}

export interface ComparisonRow {
  criterion: SessionCriterion;
  a: RatingEntry | null;
  b: RatingEntry | null;
  isDisagreement: boolean;
}

export type SideScores = Record<Side, ScoreResult>;

export interface SessionComparison {
  sessionId: string;
  mrnNo: string;
  raters: [ComparisonRater, ComparisonRater];
  rows: ComparisonRow[];
  agreement: AgreementResult;
  scores: [SideScores, SideScores];
}

interface SubmittedRater extends ComparisonRater {
  userId: string;
}

function listSubmittedRaters(sessionId: string): SubmittedRater[] {
  const rows = getDb()
    .prepare(
      `SELECT s.user_id, u.rater_id, u.full_name, s.submitted_at
       FROM rater_submissions s JOIN users u ON u.id = s.user_id
       WHERE s.session_id = ? ORDER BY u.rater_id`,
    )
    .all(sessionId) as { user_id: string; rater_id: string; full_name: string; submitted_at: string }[];
  return rows.map((r) => ({
    userId: r.user_id,
    raterId: r.rater_id,
    fullName: r.full_name,
    submittedAt: r.submitted_at,
  }));
}

function scoresBySide(rows: ComparisonRow[], pick: (row: ComparisonRow) => RatingEntry | null): SideScores {
  const scoreSide = (side: Side) =>
    scoreVerdicts(
      rows
        .filter((row) => row.criterion.side === side)
        .map((row) => ({ weight: row.criterion.weight, verdict: pick(row)?.verdict ?? null })),
    );
  return { assistant: scoreSide("assistant"), patient: scoreSide("patient") };
}

/** Null unless both raters have submitted. Callers must check admin rights. */
export async function getComparison(sessionId: string): Promise<SessionComparison | null> {
  const session = getSession(sessionId);
  const raters = listSubmittedRaters(sessionId);
  if (!session || raters.length !== REQUIRED_RATERS_PER_SESSION) return null;
  const [raterA, raterB] = raters;
  const byA = new Map(readRatings(sessionId, raterA.userId).map((r) => [r.criterionId, r]));
  const byB = new Map(readRatings(sessionId, raterB.userId).map((r) => [r.criterionId, r]));
  const rows: ComparisonRow[] = allCriteriaForSession(session, { kind: "admin" }).map((criterion) => {
    const a = byA.get(criterion.id) ?? null;
    const b = byB.get(criterion.id) ?? null;
    return { criterion, a, b, isDisagreement: isDisagreement(a?.verdict ?? null, b?.verdict ?? null) };
  });
  return {
    sessionId,
    mrnNo: session.patientMrn,
    raters: [raterA, raterB].map(({ raterId, fullName, submittedAt }) => ({ raterId, fullName, submittedAt })) as [
      ComparisonRater,
      ComparisonRater,
    ],
    rows,
    agreement: sessionAgreement(rows.map((row) => ({ a: row.a?.verdict ?? null, b: row.b?.verdict ?? null }))),
    scores: [scoresBySide(rows, (row) => row.a), scoresBySide(rows, (row) => row.b)],
  };
}

export interface AgreementSummary {
  pooled: AgreementResult;
  sessions: { sessionId: string; mrnNo: string; raterIds: [string, string]; agreement: AgreementResult }[];
  totalSessions: number;
}

export async function getAgreementSummary(): Promise<AgreementSummary> {
  const sessions: AgreementSummary["sessions"] = [];
  const all = listSessions();
  for (const { sessionId } of all) {
    const comparison = await getComparison(sessionId);
    if (!comparison) continue;
    sessions.push({
      sessionId,
      mrnNo: comparison.mrnNo,
      raterIds: [comparison.raters[0].raterId, comparison.raters[1].raterId],
      agreement: comparison.agreement,
    });
  }
  return { pooled: pooledAgreement(sessions.map((s) => s.agreement)), sessions, totalSessions: all.length };
}

// ---------------------------------------------------------------------------
// Admin: export (submitted reviews only)
// ---------------------------------------------------------------------------

export async function exportRatingRows(): Promise<RatingExportRow[]> {
  const stored = getDb()
    .prepare(
      `SELECT r.session_id, s.patient_mrn AS mrn, r.rater_id, r.side, r.criterion_id, r.weight, r.verdict,
              r.comment, sub.submitted_at
       FROM ratings r
       JOIN rater_submissions sub ON sub.session_id = r.session_id AND sub.user_id = r.user_id
       JOIN sessions s ON s.session_id = r.session_id
       ORDER BY r.session_id, r.rater_id, r.side, r.criterion_id`,
    )
    .all() as StoredRatingRow[];
  return flagCriterionSources(stored, listClinicianCriteria());
}

export async function exportScoreRows(): Promise<ScoreExportRow[]> {
  return scoreRowsFromRatings(await exportRatingRows());
}
