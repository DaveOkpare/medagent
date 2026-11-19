import assert from "node:assert/strict";
import { test } from "node:test";
import { scoreRowsFromRatings, type RatingExportRow } from "../src/lib/export-rows.ts";

function row(partial: Partial<RatingExportRow> & Pick<RatingExportRow, "criterion_id" | "weight" | "verdict">): RatingExportRow {
  return {
    session_id: "S-001",
    mrn: "PT000001",
    rater_id: "R001",
    side: "assistant",
    comment: "",
    submitted_at: "2026-11-18T10:00:00.000Z",
    source: "corpus",
    author_rater_id: "",
    ...partial,
  };
}

test("one score row per session x rater x side, using the shared scoring rule", () => {
  const scores = scoreRowsFromRatings([
    row({ criterion_id: "A", weight: 6, verdict: "met" }),
    row({ criterion_id: "B", weight: 4, verdict: "not_met" }),
    row({ criterion_id: "C", weight: -5, verdict: "met" }),
    row({ criterion_id: "D", weight: 3, verdict: "met", side: "patient" }),
    row({ criterion_id: "A", weight: 6, verdict: "na", rater_id: "R002" }),
  ]);
  assert.deepEqual(scores, [
    { session_id: "S-001", mrn: "PT000001", rater_id: "R001", side: "assistant", earned: 1, available: 10, score: 0.1 },
    { session_id: "S-001", mrn: "PT000001", rater_id: "R001", side: "patient", earned: 3, available: 3, score: 1 },
    { session_id: "S-001", mrn: "PT000001", rater_id: "R002", side: "assistant", earned: 0, available: 0, score: null },
  ]);
});

test("no rating rows means no score rows", () => {
  assert.deepEqual(scoreRowsFromRatings([]), []);
});

test("scores are rounded to four decimals", () => {
  const [scored] = scoreRowsFromRatings([
    row({ criterion_id: "A", weight: 1, verdict: "met" }),
    row({ criterion_id: "B", weight: 2, verdict: "not_met" }),
  ]);
  assert.equal(scored.score, 0.3333);
});
