import assert from "node:assert/strict";
import { test } from "node:test";
import { contribution, formatScore, scoreVerdicts, verdictFromMet } from "../src/lib/scoring.ts";

test("met awards the signed weight, not_met awards zero", () => {
  assert.equal(contribution(7, "met"), 7);
  assert.equal(contribution(-6, "met"), -6);
  assert.equal(contribution(7, "not_met"), 0);
  assert.equal(contribution(-6, "not_met"), 0);
  assert.equal(contribution(7, "na"), 0);
  assert.equal(contribution(7, null), 0);
});

test("earned sums met weights; available sums positive weights of applicable criteria", () => {
  const result = scoreVerdicts([
    { weight: 6, verdict: "met" },
    { weight: 4, verdict: "not_met" },
    { weight: -5, verdict: "met" }, // penalty: earned -5, not available
    { weight: -3, verdict: "not_met" }, // applicable but no points either way
    { weight: 9, verdict: "na" }, // excluded from available
    { weight: 8, verdict: null }, // unrated: excluded
  ]);
  assert.equal(result.earned, 1);
  assert.equal(result.available, 10);
  assert.equal(result.applicable, 4);
  assert.equal(result.score, 0.1);
});

test("score is clipped to zero when penalties outweigh credit", () => {
  const result = scoreVerdicts([
    { weight: 2, verdict: "met" },
    { weight: -10, verdict: "met" },
  ]);
  assert.equal(result.earned, -8);
  assert.equal(result.score, 0);
});

test("meeting every positive criterion scores exactly one", () => {
  const result = scoreVerdicts([
    { weight: 5, verdict: "met" },
    { weight: 3, verdict: "met" },
    { weight: -2, verdict: "not_met" },
  ]);
  assert.equal(result.score, 1);
});

test("score is null when no positive weight is applicable", () => {
  assert.equal(scoreVerdicts([]).score, null);
  assert.equal(scoreVerdicts([{ weight: 5, verdict: "na" }]).score, null);
  const onlyPenalties = scoreVerdicts([{ weight: -4, verdict: "met" }]);
  assert.equal(onlyPenalties.available, 0);
  assert.equal(onlyPenalties.earned, -4);
  assert.equal(onlyPenalties.score, null);
});

test("verdictFromMet maps the Python met field", () => {
  assert.equal(verdictFromMet(true), "met");
  assert.equal(verdictFromMet(false), "not_met");
  assert.equal(verdictFromMet(null), "na");
});

test("formatScore renders a percentage or 'no score'", () => {
  assert.equal(formatScore(0.734), "73%");
  assert.equal(formatScore(null), "no score");
});
