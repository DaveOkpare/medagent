import assert from "node:assert/strict";
import { test } from "node:test";
import { criteriaForTurn, indexCriteria, isEngineerOnly, keptAttemptIndex, redactForClinician, sideOfTurn, visibleCriteria } from "../src/lib/turn-criteria.ts";
import type { ConversationRecord, Criterion, Turn } from "../src/lib/types.ts";

const criterion = (id: string, category: string, weight = 5): Criterion => ({ id, title: id, category, match_criteria: `${id} text`, weight });

function record(): ConversationRecord {
  return {
    segments: [
      {
        segment_id: "SEG-01",
        rubric: {
          ai_agent: [criterion("A1", "safety", 8), criterion("A2", "tool_use", 4)],
          user_agent: [criterion("U1", "realism", 3)],
        },
      },
    ],
    turns: [
      {
        index: 0,
        role: "assistant",
        content: "hello",
        segment_id: "SEG-01",
        rubric_verdicts: [
          { criterion_id: "A2", met: true, weight: 4, reason: "r" },
          { criterion_id: "A1", met: false, weight: 8, reason: "r" },
        ],
        tool_calls: [{ name: "fetch_patient_profile", arguments: { patient_id: "PT1" }, result: { secret: 1 }, documents: [{ kind: "profile", ref: "PT1", label: "Profile" }] }],
      },
    ],
  } as unknown as ConversationRecord;
}

test("a user message belongs to the patient side", () => {
  assert.equal(sideOfTurn({ role: "user" }), "patient");
  assert.equal(sideOfTurn({ role: "assistant" }), "assistant");
});

test("only the tool_use category is engineer-only", () => {
  assert.equal(isEngineerOnly("tool_use"), true);
  assert.equal(isEngineerOnly("safety"), false);
});

test("a message lists the criteria the judge applied, heaviest first", () => {
  const rec = record();
  const turn = rec.turns[0] as Turn;
  const ids = criteriaForTurn(turn, indexCriteria(rec), []).map((c) => c.id);
  assert.deepEqual(ids, ["A1", "A2"]);
});

test("a clinician does not see tool_use criteria", () => {
  const rec = record();
  const all = criteriaForTurn(rec.turns[0] as Turn, indexCriteria(rec), []);
  assert.deepEqual(visibleCriteria(all, false).map((c) => c.id), ["A1"]);
  assert.equal(visibleCriteria(all, true).length, 2);
});

test("redaction removes tool_use criteria from rubrics and verdicts", () => {
  const redacted = redactForClinician(record());
  assert.deepEqual(redacted.segments[0].rubric.ai_agent.map((c) => c.id), ["A1"]);
  assert.deepEqual(redacted.turns[0].rubric_verdicts.map((v) => v.criterion_id), ["A1"]);
});

test("redaction drops tool arguments and results but keeps documents", () => {
  const call = redactForClinician(record()).turns[0].tool_calls?.[0];
  assert.equal(call?.arguments, undefined);
  assert.equal(call?.result, undefined);
  assert.equal(call?.documents?.[0].ref, "PT1");
});

test("redaction does not change the original record", () => {
  const rec = record();
  redactForClinician(rec);
  assert.equal(rec.turns[0].tool_calls?.[0].arguments !== undefined, true);
});

test("the kept draft is the recorded one", () => {
  assert.equal(keptAttemptIndex({ attempts: [{}, {}, {}] as never, kept_attempt: 1 }), 1);
});

test("without a recorded index the last draft stands", () => {
  assert.equal(keptAttemptIndex({ attempts: [{}, {}] as never }), 1);
});

test("a turn with no drafts keeps index zero", () => {
  assert.equal(keptAttemptIndex({}), 0);
});

test("a verdict with no source was ruled on by the judge", () => {
  const rec = record();
  const [first] = criteriaForTurn(rec.turns[0] as Turn, indexCriteria(rec), []);
  assert.equal(first.judge?.source, "judge");
  assert.equal(first.check, null);
});

test("a code verdict keeps its source and its criterion's rule", () => {
  const rec = record();
  const rule = { type: "called", tool: "analyze_image" };
  rec.segments[0].rubric.ai_agent[1] = { ...criterion("A2", "tool_use", 4), origin: "code", check: rule };
  (rec.turns[0] as Turn).rubric_verdicts[0] = { criterion_id: "A2", met: true, weight: 4, reason: "called once", source: "code" };
  const code = criteriaForTurn(rec.turns[0] as Turn, indexCriteria(rec), []).find((c) => c.id === "A2");
  assert.equal(code?.judge?.source, "code");
  assert.deepEqual(code?.check, rule);
  assert.equal(code?.origin, "code");
});

test("a clinician never sees a code criterion, which is a tool_use one", () => {
  const rec = record();
  rec.segments[0].rubric.ai_agent[1] = { ...criterion("A2", "tool_use", 4), origin: "code", check: { type: "called", tool: "x" } };
  const shown = redactForClinician(rec);
  assert.deepEqual(shown.turns[0].rubric_verdicts.map((v) => v.criterion_id), ["A1"]);
  assert.equal(JSON.stringify(shown).includes('"check"'), false);
});
