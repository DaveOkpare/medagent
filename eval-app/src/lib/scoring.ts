/**
 * Rubric scoring, exactly the rule in schema/rubrics.py's RubricVerdict:
 *
 *   met      awards the criterion's own signed weight (a met negative-weight
 *            criterion is a penalty)
 *   not_met  awards 0
 *   na       is not applicable and is excluded entirely
 *
 * earned    = sum of weights of met criteria
 * available = sum of positive weights of applicable (met or not met) criteria
 * score     = earned / available clipped to [0, 1]; null when available is 0
 *
 * Criteria without a verdict yet (null) are excluded, so a partial rating
 * shows the score so far.
 */
import type { Verdict } from "./types.ts";

export interface ScoredItem {
  weight: number;
  verdict: Verdict | null;
}

export interface ScoreResult {
  earned: number;
  available: number;
  /** In [0, 1], or null when no positive-weight criterion is applicable. */
  score: number | null;
  /** Criteria rated met or not met. */
  applicable: number;
}

/** Points one verdict contributes towards `earned`. */
export function contribution(weight: number, verdict: Verdict | null): number {
  return verdict === "met" ? weight : 0;
}

/** Maps the Python model's `met` (true / false / null) onto a Verdict. */
export function verdictFromMet(met: boolean | null): Verdict {
  if (met === null) return "na";
  return met ? "met" : "not_met";
}

export function scoreVerdicts(items: ScoredItem[]): ScoreResult {
  let earned = 0;
  let available = 0;
  let applicable = 0;
  for (const { weight, verdict } of items) {
    if (verdict === null || verdict === "na") continue;
    applicable += 1;
    earned += contribution(weight, verdict);
    if (weight > 0) available += weight;
  }
  const score = available === 0 ? null : Math.min(1, Math.max(0, earned / available));
  return { earned, available, score, applicable };
}

/** "73%" or "no score" for display. */
export function formatScore(score: number | null): string {
  return score === null ? "no score" : `${Math.round(score * 100)}%`;
}
