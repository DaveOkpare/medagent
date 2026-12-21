/**
 * Admin-only views over finished reviews: the side-by-side comparison of two
 * raters, pooled agreement, and the exports. Raters appear only as rater ids.
 */
import { isDisagreement, pooledAgreement, sessionAgreement, type AgreementResult } from "./agreement.ts";
import { getConversation, listConversationSummaries } from "./corpus.ts";
import { REQUIRED_RATERS_PER_SESSION } from "./assignment.ts";
import {
  flagCriterionSources,
  scoreRowsFromRatings,
  type ClinicianCriterionInfo,
  type RatingExportRow,
  type ScoreExportRow,
  type StoredRatingRow,
} from "./export-rows.ts";
import { ratingKey } from "./review-service.ts";
import { scoreVerdicts, type ScoreResult } from "./scoring.ts";
import type { Gateway } from "./store/gateway.ts";
import type { CustomCriterionRow, TurnRatingRow } from "./store/rows.ts";
import { criteriaForTurn, fromCustom, indexCriteria } from "./turn-criteria.ts";
import type { Side, TurnCriterion, Verdict } from "./types.ts";

export interface ComparisonRater {
  raterId: string;
  fullName: string;
  submittedAt: string;
}

export interface RatingEntry {
  verdict: Verdict;
  comment: string;
}

export interface ComparisonRow {
  turnIndex: number;
  turnRole: "user" | "assistant";
  criterion: TurnCriterion;
  a: RatingEntry | null;
  b: RatingEntry | null;
  isDisagreement: boolean;
  /** What the LLM judge said, for comparison with the doctors. */
  judgeVerdict: Verdict | null;
}

export type SideScores = Record<Side, ScoreResult>;

export interface SessionComparison {
  sessionKey: string;
  patientId: string;
  raters: [ComparisonRater, ComparisonRater];
  rows: ComparisonRow[];
  agreement: AgreementResult;
  scores: [SideScores, SideScores];
  judgeAgreement: [number | null, number | null];
}

function entry(row: TurnRatingRow | undefined): RatingEntry | null {
  return row ? { verdict: row.verdict, comment: row.comment } : null;
}

function scoresBySide(rows: ComparisonRow[], pick: (row: ComparisonRow) => RatingEntry | null): SideScores {
  const scoreSide = (side: Side) =>
    scoreVerdicts(rows.filter((r) => r.criterion.side === side).map((r) => ({ weight: r.criterion.weight, verdict: pick(r)?.verdict ?? null })));
  return { assistant: scoreSide("assistant"), patient: scoreSide("patient") };
}

/** Share of rated criteria on which a doctor and the LLM judge say the same (met vs not met). */
function judgeAgreement(rows: ComparisonRow[], pick: (row: ComparisonRow) => RatingEntry | null): number | null {
  const comparable = rows.filter((row) => row.judgeVerdict && ["met", "not_met"].includes(pick(row)?.verdict ?? ""));
  if (comparable.length === 0) return null;
  return comparable.filter((row) => pick(row)?.verdict === row.judgeVerdict).length / comparable.length;
}

function asCriteria(rows: CustomCriterionRow[]): TurnCriterion[] {
  return rows.map((row) => fromCustom(row, { userId: "", isAdmin: true }, "Locked"));
}

/** Null unless both raters have submitted. Callers must check admin rights. */
export async function getComparison(gateway: Gateway, key: string): Promise<SessionComparison | null> {
  const submissions = await gateway.select("submissions", { session_key: key }, { orderBy: [["rater_id", "asc"]] });
  const view = await getConversation(gateway, key, true);
  if (!view || submissions.length !== REQUIRED_RATERS_PER_SESSION) return null;
  const [profiles, ratings, custom] = await Promise.all([
    gateway.select("profiles", { id: submissions.map((s) => s.user_id) }),
    gateway.select("turn_ratings", { session_key: key }),
    gateway.select("custom_criteria", { session_key: key }, { orderBy: [["seq", "asc"]] }),
  ]);
  const [subA, subB] = submissions;
  const byUser = (userId: string) => new Map(ratings.filter((r) => r.user_id === userId).map((r) => [ratingKey(r.turn_index, r.criterion_id), r]));
  const mapA = byUser(subA.user_id);
  const mapB = byUser(subB.user_id);
  const index = indexCriteria(view.record);
  const rows: ComparisonRow[] = [];
  for (const turn of view.record.turns) {
    const own = asCriteria(custom.filter((c) => c.turn_index === turn.index));
    for (const criterion of criteriaForTurn(turn, index, own)) {
      const cell = ratingKey(turn.index, criterion.id);
      const a = entry(mapA.get(cell));
      const b = entry(mapB.get(cell));
      if (!a && !b) continue;
      rows.push({
        turnIndex: turn.index,
        turnRole: turn.role,
        criterion,
        a,
        b,
        isDisagreement: isDisagreement(a?.verdict ?? null, b?.verdict ?? null),
        judgeVerdict: criterion.judge ? (criterion.judge.met ? "met" : "not_met") : null,
      });
    }
  }
  const rater = (sub: (typeof submissions)[number]): ComparisonRater => ({
    raterId: sub.rater_id,
    fullName: profiles.find((p) => p.id === sub.user_id)?.full_name ?? sub.rater_id,
    submittedAt: sub.submitted_at,
  });
  return {
    sessionKey: key,
    patientId: view.summary.patient_id,
    raters: [rater(subA), rater(subB)],
    rows,
    agreement: sessionAgreement(rows.map((row) => ({ a: row.a?.verdict ?? null, b: row.b?.verdict ?? null }))),
    scores: [scoresBySide(rows, (r) => r.a), scoresBySide(rows, (r) => r.b)],
    judgeAgreement: [judgeAgreement(rows, (r) => r.a), judgeAgreement(rows, (r) => r.b)],
  };
}

export interface AgreementSummary {
  pooled: AgreementResult;
  sessions: { sessionKey: string; patientId: string; raterIds: [string, string]; agreement: AgreementResult }[];
  totalSessions: number;
  judge: { agreed: number; compared: number };
}

export async function getAgreementSummary(gateway: Gateway): Promise<AgreementSummary> {
  const sessions: AgreementSummary["sessions"] = [];
  const summaries = await listConversationSummaries(gateway);
  let agreed = 0;
  let compared = 0;
  for (const { session_key } of summaries) {
    const comparison = await getComparison(gateway, session_key);
    if (!comparison) continue;
    sessions.push({
      sessionKey: session_key,
      patientId: comparison.patientId,
      raterIds: [comparison.raters[0].raterId, comparison.raters[1].raterId],
      agreement: comparison.agreement,
    });
    for (const pick of [(r: ComparisonRow) => r.a, (r: ComparisonRow) => r.b]) {
      const rows = comparison.rows.filter((r) => r.judgeVerdict && ["met", "not_met"].includes(pick(r)?.verdict ?? ""));
      compared += rows.length;
      agreed += rows.filter((r) => pick(r)?.verdict === r.judgeVerdict).length;
    }
  }
  return {
    pooled: pooledAgreement(sessions.map((s) => s.agreement)),
    sessions,
    totalSessions: summaries.length,
    judge: { agreed, compared },
  };
}

async function clinicianCriteria(gateway: Gateway): Promise<Map<string, ClinicianCriterionInfo>> {
  const rows = await gateway.select("custom_criteria");
  return new Map(rows.map((row) => [row.id, { authorRaterId: row.rater_id, text: row.match_criteria }]));
}

export async function exportRatingRows(gateway: Gateway): Promise<RatingExportRow[]> {
  const [ratings, submissions] = await Promise.all([gateway.select("turn_ratings"), gateway.select("submissions")]);
  const submittedAt = new Map(submissions.map((s) => [`${s.session_key}|${s.user_id}`, s.submitted_at]));
  const stored: StoredRatingRow[] = ratings
    .filter((r) => submittedAt.has(`${r.session_key}|${r.user_id}`))
    .map((r) => ({
      session_key: r.session_key,
      patient_id: r.session_key.split("_")[0],
      turn_index: r.turn_index,
      rater_id: r.rater_id,
      side: r.side,
      criterion_id: r.criterion_id,
      weight: r.weight,
      verdict: r.verdict,
      comment: r.comment,
      submitted_at: submittedAt.get(`${r.session_key}|${r.user_id}`) ?? "",
    }))
    .sort((a, b) => a.session_key.localeCompare(b.session_key) || a.rater_id.localeCompare(b.rater_id) || a.turn_index - b.turn_index || a.criterion_id.localeCompare(b.criterion_id));
  return flagCriterionSources(stored, await clinicianCriteria(gateway));
}

export async function exportScoreRows(gateway: Gateway): Promise<ScoreExportRow[]> {
  return scoreRowsFromRatings(await exportRatingRows(gateway));
}
