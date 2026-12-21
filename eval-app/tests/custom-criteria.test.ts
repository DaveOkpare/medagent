import assert from "node:assert/strict";
import { test } from "node:test";
import {
  checkCanAdd, checkCanModify, customCriterionId, isCustomCriterionId, MAX_CUSTOM_CRITERIA_PER_RATER, MAX_CUSTOM_TEXT_LENGTH, titleFromText, validateCustomCriterionInput,
} from "../src/lib/custom-criteria.ts";

const valid = { turnIndex: 2, text: "Asks about pregnancy", weight: 5 };

test("a complete criterion validates and gets the default category", () => {
  const result = validateCustomCriterionInput(valid);
  assert.deepEqual(result, { ok: true, value: { turnIndex: 2, text: "Asks about pregnancy", weight: 5, category: "clinician_added" } });
});

test("empty text is refused", () => {
  assert.equal(validateCustomCriterionInput({ ...valid, text: "  " }).ok, false);
});

test("text at the limit is accepted and one over is refused", () => {
  assert.equal(validateCustomCriterionInput({ ...valid, text: "x".repeat(MAX_CUSTOM_TEXT_LENGTH) }).ok, true);
  assert.equal(validateCustomCriterionInput({ ...valid, text: "x".repeat(MAX_CUSTOM_TEXT_LENGTH + 1) }).ok, false);
});

test("weight zero, fractional and out of range are refused", () => {
  for (const weight of [0, 1.5, 11, -11]) assert.equal(validateCustomCriterionInput({ ...valid, weight }).ok, false, `weight ${weight}`);
});

test("a negative weight within range is a penalty and accepted", () => {
  assert.equal(validateCustomCriterionInput({ ...valid, weight: -5 }).ok, true);
});

test("a negative message index is refused", () => {
  assert.equal(validateCustomCriterionInput({ ...valid, turnIndex: -1 }).ok, false);
});

test("the title is the first line, shortened", () => {
  assert.equal(titleFromText("first\nsecond"), "first");
  assert.ok(titleFromText("y".repeat(200)).length <= 80);
});

test("custom ids carry the prefix and the session key", () => {
  const id = customCriterionId("PT1_S-1", 3);
  assert.equal(id, "CUSTOM-PT1_S-1-3");
  assert.equal(isCustomCriterionId(id), true);
  assert.equal(isCustomCriterionId("A1"), false);
});

test("nothing can be added once a rater has submitted", () => {
  assert.equal(checkCanAdd({ submittedRaterCount: 1, ownCriteriaCount: 0 }).ok, false);
});

test("the per-rater limit is enforced at the boundary", () => {
  assert.equal(checkCanAdd({ submittedRaterCount: 0, ownCriteriaCount: MAX_CUSTOM_CRITERIA_PER_RATER - 1 }).ok, true);
  assert.equal(checkCanAdd({ submittedRaterCount: 0, ownCriteriaCount: MAX_CUSTOM_CRITERIA_PER_RATER }).ok, false);
});

test("only the author may modify a criterion", () => {
  const context = { authorUserId: "a", viewerUserId: "b", otherRatersWhoRated: 0, viewerHasSubmitted: false };
  assert.equal(checkCanModify(context).ok, false);
  assert.equal(checkCanModify({ ...context, viewerUserId: "a" }).ok, true);
});

test("a criterion another rater has rated is locked", () => {
  assert.equal(checkCanModify({ authorUserId: "a", viewerUserId: "a", otherRatersWhoRated: 1, viewerHasSubmitted: false }).ok, false);
});
