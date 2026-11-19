import assert from "node:assert/strict";
import { test } from "node:test";
import { buildSessionCriteria, formatCategory, groupBySideAndCategory, type RawCriterion, type RubricLibrary } from "../src/lib/rubrics.ts";

function raw(id: string, category: string, weight = 5): RawCriterion {
  return { id, title: `title ${id}`, category, match_criteria: `Ensures that ${id}.`, weight };
}

const LIBRARY: RubricLibrary = {
  genericAssistant: [raw("GA1", "accuracy"), raw("GA2", "tool_use")],
  genericPatient: [raw("GP1", "persona_fidelity")],
  themes: {
    "Theme one": { ai_agent: [raw("T1A", "accuracy", -4)], user_agent: [raw("T1P", "persona_fidelity")] },
    "Theme two": { ai_agent: [raw("T2A", "tool_use")], user_agent: [] },
  },
};

test("combines the generic list and every named theme, per side", () => {
  const criteria = buildSessionCriteria(LIBRARY, ["Theme one", "Theme two"]);
  assert.deepEqual(
    criteria.map((c) => [c.id, c.side, c.source, c.theme]),
    [
      ["GA1", "assistant", "generic", null],
      ["GA2", "assistant", "generic", null],
      ["T1A", "assistant", "theme", "Theme one"],
      ["T2A", "assistant", "theme", "Theme two"],
      ["GP1", "patient", "generic", null],
      ["T1P", "patient", "theme", "Theme one"],
    ],
  );
  assert.equal(criteria.find((c) => c.id === "T1A")?.weight, -4);
  assert.equal(criteria[0].matchCriteria, "Ensures that GA1.");
});

test("a session without themes gets only the generic criteria", () => {
  assert.deepEqual(buildSessionCriteria(LIBRARY, []).map((c) => c.id), ["GA1", "GA2", "GP1"]);
});

test("unknown themes are ignored and repeated themes do not duplicate criteria", () => {
  const ids = buildSessionCriteria(LIBRARY, ["Nope", "Theme one", "Theme one"]).map((c) => c.id);
  assert.deepEqual(ids, ["GA1", "GA2", "T1A", "GP1", "T1P"]);
});

test("grouping nests category under side and keeps first-seen order", () => {
  const groups = groupBySideAndCategory(buildSessionCriteria(LIBRARY, ["Theme one", "Theme two"]));
  assert.deepEqual(groups.map((g) => g.side), ["assistant", "patient"]);
  assert.deepEqual(
    groups[0].categories.map((c) => [c.category, c.criteria.map((x) => x.id)]),
    [
      ["accuracy", ["GA1", "T1A"]],
      ["tool_use", ["GA2", "T2A"]],
    ],
  );
});

test("grouping an empty list yields no groups", () => {
  assert.deepEqual(groupBySideAndCategory([]), []);
});

test("formatCategory humanises snake case", () => {
  assert.equal(formatCategory("clinical_reasoning"), "Clinical reasoning");
});
