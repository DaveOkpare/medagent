import assert from "node:assert/strict";
import { test } from "node:test";
import { applyEdits, countChangedFields, fieldEdits, getAtPath, parsePath, setAtPath } from "../src/lib/edit-overlay.ts";
import type { RecordEditRow } from "../src/lib/store/rows.ts";

function edit(field: string, original: unknown, edited: unknown, createdAt: string): RecordEditRow {
  return {
    id: `${field}-${createdAt}`,
    scope: "PT1",
    entity_type: "encounter",
    entity_key: "PT1:0",
    field,
    original,
    edited,
    reason: "check",
    origin: "clinician_edit",
    user_id: "u1",
    rater_id: "R001",
    created_at: createdAt,
  };
}

test("numeric path parts become array indexes", () => {
  assert.deepEqual(parsePath("lab_results.2.metrics.1.name"), ["lab_results", 2, "metrics", 1, "name"]);
});

test("getAtPath reads through arrays and objects", () => {
  assert.equal(getAtPath({ a: [{ b: 5 }] }, "a.0.b"), 5);
});

test("getAtPath returns undefined for a missing branch", () => {
  assert.equal(getAtPath({ a: 1 }, "a.b.c"), undefined);
});

test("setAtPath leaves the original untouched", () => {
  const original = { vitals: { pulse: 80 } };
  const next = setAtPath(original, "vitals.pulse", 90);
  assert.equal(original.vitals.pulse, 80);
  assert.equal(next.vitals.pulse, 90);
});

test("setAtPath keeps arrays as arrays", () => {
  const next = setAtPath({ list: ["a", "b"] }, "list.1", "c");
  assert.deepEqual(next.list, ["a", "c"]);
});

test("the latest edit of a field wins", () => {
  const edits = [edit("note", "a", "b", "2026-01-01"), edit("note", "a", "c", "2026-01-02")];
  assert.equal(applyEdits({ note: "a" }, edits).note, "c");
});

test("edits of different fields all apply", () => {
  const edits = [edit("x", 1, 2, "2026-01-01"), edit("y", 1, 3, "2026-01-02")];
  assert.deepEqual(applyEdits({ x: 1, y: 1 }, edits), { x: 2, y: 3 });
});

test("fieldEdits reports the number of revisions of a field", () => {
  const edits = [edit("note", "a", "b", "2026-01-01"), edit("note", "a", "c", "2026-01-02")];
  assert.equal(fieldEdits(edits).note.revisions, 2);
});

test("restoring the original value clears the changed flag", () => {
  const edits = [edit("note", "a", "b", "2026-01-01"), edit("note", "a", "a", "2026-01-02")];
  assert.equal(fieldEdits(edits).note.changed, false);
  assert.equal(countChangedFields(edits), 0);
});

test("no edits leaves the record as it was", () => {
  const record = { a: 1 };
  assert.equal(applyEdits(record, []), record);
});
