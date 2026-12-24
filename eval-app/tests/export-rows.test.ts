import assert from "node:assert/strict";
import { test } from "node:test";
import { flagCriterionSources, scoreRowsFromRatings, type RatingExportRow } from "../src/lib/export-rows.ts";

function row(partial: Partial<RatingExportRow> & Pick<RatingExportRow, "criterion_id" | "weight" | "verdict">): RatingExportRow {
  return {
    session_key: "S-001",
    patient_id: "PT000001",
    turn_index: 0,
    turn_origin: "corpus",
    rater_id: "R001",
    side: "assistant",
    comment: "",
    submitted_at: "2026-11-18T10:00:00.000Z",
    source: "corpus",
    author_rater_id: "",
    criterion_text: "",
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
    { session_key: "S-001", patient_id: "PT000001", rater_id: "R001", side: "assistant", earned: 1, available: 10, score: 0.1 },
    { session_key: "S-001", patient_id: "PT000001", rater_id: "R001", side: "patient", earned: 3, available: 3, score: 1 },
    { session_key: "S-001", patient_id: "PT000001", rater_id: "R002", side: "assistant", earned: 0, available: 0, score: null },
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

test("a clinician criterion carries its author and its wording into the export", () => {
  const stored = { session_key: "S-001", patient_id: "PT000001", turn_index: 0, rater_id: "R002", side: "assistant" as const, weight: 4,
    verdict: "met" as const, comment: "", submitted_at: "2026-11-18T10:00:00.000Z" };
  const flagged = flagCriterionSources(
    [{ ...stored, criterion_id: "CUSTOM-S-001-1" }, { ...stored, criterion_id: "GEN-AI-001" }],
    new Map([["CUSTOM-S-001-1", { authorRaterId: "R002", text: "Asks about pregnancy before advising" }]]),
  );
  assert.equal(flagged[0].source, "clinician");
  assert.equal(flagged[0].author_rater_id, "R002");
  assert.equal(flagged[0].criterion_text, "Asks about pregnancy before advising");
  assert.equal(flagged[1].source, "corpus");
  assert.equal(flagged[1].criterion_text, "");
});
