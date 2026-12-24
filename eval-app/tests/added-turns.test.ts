import assert from "node:assert/strict";
import { test } from "node:test";
import { ADDED_TURN_INDEX_BASE, MAX_ADDED_TURN_LENGTH, addedTurnIndex, isAddedTurnIndex, mergeAddedTurns, validateAddedTurnInput } from "../src/lib/added-turns.ts";
import type { AddedTurnRow } from "../src/lib/store/rows.ts";
import type { Turn } from "../src/lib/types.ts";

const turn = (index: number, role: Turn["role"] = "user"): Turn => ({ index, role, segment_id: "SEG-01", content: `t${index}`, score: null, accepted: true, rubric_verdicts: [] });

function added(seq: number, after: number, role: AddedTurnRow["role"] = "assistant"): AddedTurnRow {
  return { id: `A${seq}`, session_key: "K", seq, turn_index: addedTurnIndex(seq), after_turn_index: after, segment_id: "SEG-01", role, content: `a${seq}`, reason: "why", origin: "clinician_added", user_id: "u", rater_id: "R001", created_at: "t", updated_at: "t" };
}

const order = (turns: Turn[]) => turns.map((t) => t.content);

test("an added message's index can never meet a corpus message's", () => {
  assert.equal(addedTurnIndex(3), ADDED_TURN_INDEX_BASE + 3);
  assert.equal(isAddedTurnIndex(addedTurnIndex(1)), true);
  assert.equal(isAddedTurnIndex(ADDED_TURN_INDEX_BASE - 1), false);
});

test("with nothing added the messages are returned as they are", () => {
  const turns = [turn(0), turn(1)];
  assert.equal(mergeAddedTurns(turns, []), turns);
});

test("an added message sits right after the message it follows", () => {
  assert.deepEqual(order(mergeAddedTurns([turn(0), turn(1), turn(2)], [added(1, 1)])), ["t0", "t1", "a1", "t2"]);
});

test("several after the same message keep the order they were added in", () => {
  assert.deepEqual(order(mergeAddedTurns([turn(0), turn(1)], [added(2, 0), added(1, 0)])), ["t0", "a1", "a2", "t1"]);
});

test("a message added after an added one follows it", () => {
  assert.deepEqual(order(mergeAddedTurns([turn(0), turn(1)], [added(1, 0), added(2, addedTurnIndex(1), "user")])), ["t0", "a1", "a2", "t1"]);
});

test("a message whose anchor is gone goes last", () => {
  assert.deepEqual(order(mergeAddedTurns([turn(0), turn(1)], [added(1, 77)])), ["t0", "t1", "a1"]);
});

test("an added message carries who wrote it and why, and no judge", () => {
  const [, merged] = mergeAddedTurns([turn(0)], [added(1, 0)]);
  assert.equal(merged.added?.authorRaterId, "R001");
  assert.equal(merged.added?.origin, "clinician_added");
  assert.equal(merged.score, null);
  assert.deepEqual(merged.rubric_verdicts, []);
});

test("input is checked: anchor, role and text", () => {
  assert.equal(validateAddedTurnInput({ afterTurnIndex: 0, role: "user", content: " hi " }).ok, true);
  assert.equal(validateAddedTurnInput({ afterTurnIndex: -1, role: "user", content: "x" }).ok, false);
  assert.equal(validateAddedTurnInput({ afterTurnIndex: 1.5, role: "user", content: "x" }).ok, false);
  assert.equal(validateAddedTurnInput({ afterTurnIndex: 0, role: "system", content: "x" }).ok, false);
  assert.equal(validateAddedTurnInput({ afterTurnIndex: 0, role: "user", content: "   " }).ok, false);
  assert.equal(validateAddedTurnInput({ afterTurnIndex: 0, role: "user", content: "x".repeat(MAX_ADDED_TURN_LENGTH + 1) }).ok, false);
});
