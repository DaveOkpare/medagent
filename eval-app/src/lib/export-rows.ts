/**
 * Row shapes for the admin export. One rating row per session x turn x rater x
 * criterion (submitted reviews only), and one score row per session x rater x
 * side derived from those same rows. Raters appear only as their anonymised
 * rater id -- never an email or a name.
 */
import { isAddedTurnIndex } from "./added-turns.ts";
import { ORIGIN_ADDED } from "./provenance.ts";
import { scoreVerdicts } from "./scoring.ts";
import type { Side, Verdict } from "./types.ts";

export type ExportCriterionSource = "corpus" | "clinician";

export interface RatingExportRow {
  session_key: string;
  patient_id: string;
  turn_index: number;
  rater_id: string;
  side: Side;
  criterion_id: string;
  weight: number;
  verdict: Verdict;
  comment: string;
  submitted_at: string;
  /** `clinician_added` for a message a doctor wrote into the conversation; `corpus` for the generated ones. */
  turn_origin: "corpus" | typeof ORIGIN_ADDED;
  /** "clinician" for a criterion a rater added during review. */
  source: ExportCriterionSource;
  /** Anonymised rater id of the author of a clinician criterion; empty otherwise. */
  author_rater_id: string;
  /** The wording of a clinician criterion; empty for a corpus criterion, whose text lives in the record. */
  criterion_text: string;
}

export type StoredRatingRow = Omit<RatingExportRow, "source" | "author_rater_id" | "criterion_text" | "turn_origin">;

export interface ClinicianCriterionInfo {
  authorRaterId: string;
  text: string;
}

export interface ScoreExportRow {
  session_key: string;
  patient_id: string;
  rater_id: string;
  side: Side;
  earned: number;
  available: number;
  /** In [0, 1]; null when available is 0. */
  score: number | null;
}

export const RATING_COLUMNS: (keyof RatingExportRow)[] = [
  "session_key",
  "patient_id",
  "turn_index",
  "turn_origin",
  "rater_id",
  "side",
  "criterion_id",
  "weight",
  "verdict",
  "comment",
  "submitted_at",
  "source",
  "author_rater_id",
  "criterion_text",
];

export const SCORE_COLUMNS: (keyof ScoreExportRow)[] = [
  "session_key",
  "patient_id",
  "rater_id",
  "side",
  "earned",
  "available",
  "score",
];

/** Flags each rating row with where its criterion came from, given the
 * clinician-authored criteria of the sessions (criterion id -> author and wording). */
export function flagCriterionSources(
  rows: StoredRatingRow[],
  clinicianCriteria: Map<string, ClinicianCriterionInfo>,
): RatingExportRow[] {
  return rows.map((row) => {
    const turn_origin = isAddedTurnIndex(row.turn_index) ? ORIGIN_ADDED : "corpus";
    const added = clinicianCriteria.get(row.criterion_id);
    return added === undefined
      ? { ...row, turn_origin, source: "corpus", author_rater_id: "", criterion_text: "" }
      : { ...row, turn_origin, source: "clinician", author_rater_id: added.authorRaterId, criterion_text: added.text };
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
    const key = JSON.stringify([row.session_key, row.rater_id, row.side]);
    groups.set(key, [...(groups.get(key) ?? []), row]);
  }
  return [...groups.values()].map((group) => {
    const { earned, available, score } = scoreVerdicts(group.map((r) => ({ weight: r.weight, verdict: r.verdict })));
    const { session_key, patient_id, rater_id, side } = group[0];
    return { session_key, patient_id, rater_id, side, earned, available, score: roundScore(score) };
  });
}
