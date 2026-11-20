import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  appendCustomCriteria,
  checkCanAdd,
  checkCanModify,
  customCriterionId,
  isCustomCriterionId,
  MAX_CUSTOM_CRITERIA_PER_RATER,
  MAX_CUSTOM_TEXT_LENGTH,
  toSessionCriterion,
  validateCustomCriterionInput,
  type CustomCriterionRow,
} from "../src/lib/custom-criteria.ts";
import { flagCriterionSources, scoreRowsFromRatings, type StoredRatingRow } from "../src/lib/export-rows.ts";
import { scoreVerdicts } from "../src/lib/scoring.ts";
import { toCsv } from "../src/lib/csv.ts";
import { RATING_COLUMNS } from "../src/lib/export-rows.ts";
import type { SessionCriterion } from "../src/lib/types.ts";

const THEMES = ["Diabetes", "Asthma"];
const valid = { text: "Ensures that the assistant asks about foot checks.", side: "ai_agent", weight: 6 };

function accepted(body: Record<string, unknown>) {
  const result = validateCustomCriterionInput(body, THEMES);
  assert.ok(result.ok, JSON.stringify(result));
  return result.value;
}

function rejected(body: Record<string, unknown>): string {
  const result = validateCustomCriterionInput(body, THEMES);
  assert.ok(!result.ok, "expected a rejection");
  return result.error;
}

test("a valid body maps the API side onto the app side and trims the text", () => {
  assert.deepEqual(accepted({ ...valid, text: "  padded  ", theme: "Asthma" }), {
    text: "padded",
    side: "assistant",
    weight: 6,
    theme: "Asthma",
  });
  assert.equal(accepted({ ...valid, side: "user_agent", weight: -3 }).side, "patient");
});

test("text is required, trimmed and capped at the limit", () => {
  assert.match(rejected({ ...valid, text: "   " }), /text is required/);
  assert.match(rejected({ ...valid, text: undefined }), /text is required/);
  assert.match(rejected({ ...valid, text: 5 }), /text is required/);
  assert.equal(accepted({ ...valid, text: "x".repeat(MAX_CUSTOM_TEXT_LENGTH) }).text.length, MAX_CUSTOM_TEXT_LENGTH);
  assert.match(rejected({ ...valid, text: "x".repeat(MAX_CUSTOM_TEXT_LENGTH + 1) }), /limited to 300/);
  assert.equal(accepted({ ...valid, text: ` ${"x".repeat(MAX_CUSTOM_TEXT_LENGTH)} ` }).text.length, MAX_CUSTOM_TEXT_LENGTH);
});

test("side must be one of the rubric-file names", () => {
  assert.match(rejected({ ...valid, side: "assistant" }), /side must be/);
  assert.match(rejected({ ...valid, side: undefined }), /side must be/);
});

test("weight is a whole number from -10 to 10 and never 0", () => {
  for (const weight of [-10, -1, 1, 10]) assert.equal(accepted({ ...valid, weight }).weight, weight);
  for (const weight of [0, 11, -11, 2.5, NaN, Infinity, "5", null, undefined]) {
    assert.match(rejected({ ...valid, weight }), /weight must be/, String(weight));
  }
});

test("theme is optional but must be one of the session's own", () => {
  assert.equal(accepted(valid).theme, null);
  assert.equal(accepted({ ...valid, theme: null }).theme, null);
  assert.equal(accepted({ ...valid, theme: "" }).theme, null);
  assert.match(rejected({ ...valid, theme: "Cardiology" }), /theme must be/);
  assert.match(rejected({ ...valid, theme: 3 }), /theme must be/);
});

test("ids carry the session and sequence, and never look like a corpus id", () => {
  assert.equal(customCriterionId("S-001", 3), "CUSTOM-S-001-3");
  assert.notEqual(customCriterionId("S-001", 1), customCriterionId("S-001", 2));
  assert.notEqual(customCriterionId("S-001", 11), customCriterionId("S-001-1", 1));
  assert.ok(isCustomCriterionId("CUSTOM-S-001-3"));
  assert.ok(!isCustomCriterionId("GEN-AI-001"));
  const corpusIds = ["general_rubrics_ai_agent", "general_rubrics_user_agent", "theme_based_rubrics"].flatMap((name) =>
    JSON.stringify(JSON.parse(readFileSync(new URL(`../src/data/${name}.json`, import.meta.url), "utf8")))
      .match(/"id":"[^"]+"/g)!,
  );
  assert.ok(corpusIds.length > 100);
  assert.ok(corpusIds.every((id) => !isCustomCriterionId(id.slice(6, -1))));
});

const modify = { authorUserId: "u1", viewerUserId: "u1", otherRatersWhoRated: 0, viewerHasSubmitted: false };

test("the author may modify while nobody else has rated it", () => {
  assert.deepEqual(checkCanModify(modify), { ok: true });
});

test("another rater's rating locks the criterion", () => {
  const result = checkCanModify({ ...modify, otherRatersWhoRated: 1 });
  assert.ok(!result.ok && result.status === 409 && /Locked/.test(result.reason));
});

test("only the author may modify, and not after submitting", () => {
  const stranger = checkCanModify({ ...modify, viewerUserId: "u2" });
  assert.ok(!stranger.ok && stranger.status === 403);
  const submitted = checkCanModify({ ...modify, viewerHasSubmitted: true });
  assert.ok(!submitted.ok && submitted.status === 409);
});

test("adding is refused once any rater has submitted or the per-rater cap is hit", () => {
  assert.deepEqual(checkCanAdd({ submittedRaterCount: 0, ownCriteriaCount: 0 }), { ok: true });
  assert.deepEqual(checkCanAdd({ submittedRaterCount: 0, ownCriteriaCount: MAX_CUSTOM_CRITERIA_PER_RATER - 1 }), { ok: true });
  assert.ok(!checkCanAdd({ submittedRaterCount: 1, ownCriteriaCount: 0 }).ok);
  assert.ok(!checkCanAdd({ submittedRaterCount: 0, ownCriteriaCount: MAX_CUSTOM_CRITERIA_PER_RATER }).ok);
});

const row: CustomCriterionRow = {
  id: "CUSTOM-S-001-1",
  text: "Fails to ask about allergies.",
  side: "assistant",
  weight: -4,
  theme: null,
  userId: "u1",
  raterId: "R001",
  createdAt: "2026-11-18T10:00:00.000Z",
};
const state = { otherRatersWhoRated: 0, viewerHasSubmitted: false };

test("a stored criterion becomes a clinician-sourced session criterion", () => {
  const criterion = toSessionCriterion(row, { kind: "rater", userId: "u1" }, state);
  assert.equal(criterion.source, "clinician");
  assert.equal(criterion.matchCriteria, row.text);
  assert.equal(criterion.weight, -4);
  assert.deepEqual(criterion.custom, {
    authorRaterId: null,
    createdAt: row.createdAt,
    mine: true,
    editable: true,
    lockedReason: null,
  });
});

test("authorship is hidden from raters and shown to admins; only the author can edit", () => {
  const other = toSessionCriterion(row, { kind: "rater", userId: "u2" }, state).custom!;
  assert.deepEqual([other.authorRaterId, other.mine, other.editable], [null, false, false]);
  const admin = toSessionCriterion(row, { kind: "admin" }, state).custom!;
  assert.deepEqual([admin.authorRaterId, admin.mine, admin.editable], ["R001", false, false]);
  const locked = toSessionCriterion(row, { kind: "rater", userId: "u1" }, { ...state, otherRatersWhoRated: 1 }).custom!;
  assert.deepEqual([locked.mine, locked.editable], [true, false]);
  assert.match(locked.lockedReason!, /another rater/);
});

const corpusCriterion: SessionCriterion = {
  id: "GEN-AI-001",
  title: "t",
  category: "history_taking",
  matchCriteria: "Ensures that x.",
  weight: 6,
  side: "assistant",
  source: "generic",
  theme: null,
};

test("custom criteria follow the corpus ones and never duplicate an id", () => {
  const custom = toSessionCriterion(row, { kind: "none" }, state);
  assert.deepEqual(appendCustomCriteria([corpusCriterion], [custom]).map((c) => c.id), ["GEN-AI-001", "CUSTOM-S-001-1"]);
  assert.equal(appendCustomCriteria([corpusCriterion, custom], [custom]).length, 2);
});

test("custom criteria count in the score with the same arithmetic as corpus ones", () => {
  const custom = toSessionCriterion(row, { kind: "none" }, state);
  const positive = toSessionCriterion({ ...row, id: "CUSTOM-S-001-2", weight: 3 }, { kind: "none" }, state);
  const criteria = appendCustomCriteria([corpusCriterion], [custom, positive]);
  const verdicts: Record<string, "met" | "not_met" | "na"> = {
    "GEN-AI-001": "met",
    "CUSTOM-S-001-1": "met",
    "CUSTOM-S-001-2": "met",
  };
  const result = scoreVerdicts(criteria.map((c) => ({ weight: c.weight, verdict: verdicts[c.id] })));
  assert.deepEqual([result.earned, result.available, result.applicable], [5, 9, 3]);
  const withoutCustom = scoreVerdicts([{ weight: 6, verdict: "met" }]);
  assert.notEqual(result.score, withoutCustom.score);
});

const stored: StoredRatingRow = {
  session_id: "S-001",
  mrn: "PT000001",
  rater_id: "R002",
  side: "assistant",
  criterion_id: "CUSTOM-S-001-1",
  weight: -4,
  verdict: "met",
  comment: "",
  submitted_at: "2026-11-18T11:00:00.000Z",
};

test("export rows flag clinician criteria with the author's rater id", () => {
  const rows = flagCriterionSources(
    [stored, { ...stored, criterion_id: "GEN-AI-001", weight: 6 }],
    new Map([["CUSTOM-S-001-1", { authorRaterId: "R001", text: "Asks about pregnancy" }]]),
  );
  assert.deepEqual(
    rows.map((r) => [r.criterion_id, r.source, r.author_rater_id]),
    [
      ["CUSTOM-S-001-1", "clinician", "R001"],
      ["GEN-AI-001", "corpus", ""],
    ],
  );
  assert.ok(RATING_COLUMNS.includes("source") && RATING_COLUMNS.includes("author_rater_id"));
});

test("score export rows include custom criteria", () => {
  const rows = flagCriterionSources(
    [stored, { ...stored, criterion_id: "GEN-AI-001", weight: 6, verdict: "met" }],
    new Map([["CUSTOM-S-001-1", { authorRaterId: "R001", text: "Asks about pregnancy" }]]),
  );
  const [score] = scoreRowsFromRatings(rows);
  assert.deepEqual([score.earned, score.available], [2, 6]);
});

test("a clinician's comment starting with a formula character is neutralised in the CSV", () => {
  const [flagged] = flagCriterionSources([{ ...stored, comment: "=HYPERLINK(\"http://x\")" }], new Map());
  const csv = toCsv(RATING_COLUMNS, [flagged]);
  assert.ok(csv.includes(`"'=HYPERLINK(""http://x"")"`), csv);
  assert.ok(csv.includes(",-4,"), "numeric weights stay numeric");
});
