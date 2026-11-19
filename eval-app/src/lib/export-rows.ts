/**
 * Row shapes for the admin export. One rating row per session x rater x
 * criterion (submitted reviews only), and one score row per session x rater x
 * side derived from those same rows. Raters appear only as their anonymised
 * rater id -- never an email or a name.
 */
import { scoreVerdicts } from "./scoring.ts";
import type { Side, Verdict } from "./types.ts";

export type ExportCriterionSource = "corpus" | "clinician";

export interface RatingExportRow {
  session_id: string;
  mrn: string;
  rater_id: string;
  side: Side;
  criterion_id: string;
  weight: number;
  verdict: Verdict;
  comment: string;
  submitted_at: string;
  /** "clinician" for a criterion a rater added during review. */
  source: ExportCriterionSource;
  /** Anonymised rater id of the author of a clinician criterion; empty otherwise. */
  author_rater_id: string;
}

export type StoredRatingRow = Omit<RatingExportRow, "source" | "author_rater_id">;

export interface ScoreExportRow {
  session_id: string;
  mrn: string;
  rater_id: string;
  side: Side;
  earned: number;
  available: number;
  /** In [0, 1]; null when available is 0. */
  score: number | null;
}

export const RATING_COLUMNS: (keyof RatingExportRow)[] = [
  "session_id",
  "mrn",
  "rater_id",
  "side",
  "criterion_id",
  "weight",
  "verdict",
  "comment",
  "submitted_at",
  "source",
  "author_rater_id",
];

export const SCORE_COLUMNS: (keyof ScoreExportRow)[] = [
  "session_id",
  "mrn",
  "rater_id",
  "side",
  "earned",
  "available",
  "score",
];

/** Flags each rating row with where its criterion came from, given the
 * clinician-authored criteria of the sessions (criterion id -> author rater id). */
export function flagCriterionSources(rows: StoredRatingRow[], authorByCriterionId: Map<string, string>): RatingExportRow[] {
  return rows.map((row) => {
    const author = authorByCriterionId.get(row.criterion_id);
    return author === undefined
      ? { ...row, source: "corpus", author_rater_id: "" }
      : { ...row, source: "clinician", author_rater_id: author };
  });
}

const SCORE_DECIMALS = 4;

function roundScore(score: number | null): number | null {
  if (score === null) return null;
  const factor = 10 ** SCORE_DECIMALS;
  return Math.round(score * factor) / factor;
}

/** Groups rating rows by session x rater x side (in order of first appearance)
 * and scores each group with the shared scoring rule. */
export function scoreRowsFromRatings(rows: RatingExportRow[]): ScoreExportRow[] {
  const groups = new Map<string, RatingExportRow[]>();
  for (const row of rows) {
    const key = JSON.stringify([row.session_id, row.rater_id, row.side]);
    groups.set(key, [...(groups.get(key) ?? []), row]);
  }
  return [...groups.values()].map((group) => {
    const { earned, available, score } = scoreVerdicts(group.map((r) => ({ weight: r.weight, verdict: r.verdict })));
    const { session_id, mrn, rater_id, side } = group[0];
    return { session_id, mrn, rater_id, side, earned, available, score: roundScore(score) };
  });
}
