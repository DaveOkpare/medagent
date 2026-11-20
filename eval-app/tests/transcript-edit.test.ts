import assert from "node:assert/strict";
import { test } from "node:test";
import { MAX_TURNS_PER_SESSION, MAX_TURN_TEXT_LENGTH, transcriptIsClosed, validateTurns } from "../src/lib/transcript-edit.ts";

function turn(position: number, overrides: Record<string, unknown> = {}) {
  return { id: `T${position}`, turnIndex: position + 1, role: position % 2 === 0 ? "user" : "assistant", content: "hello",
    thought: null, segmentId: null, toolCalls: [], toolResults: [], ...overrides };
}

function rejected(value: unknown): string {
  const result = validateTurns(value);
  assert.equal(result.ok, false);
  return result.ok ? "" : result.error;
}

test("a well-formed transcript is accepted unchanged", () => {
  const turns = [turn(0), turn(1)];
  const result = validateTurns(turns);
  assert.ok(result.ok && result.turns === turns);
});

test("anything but a list is refused", () => {
  assert.match(rejected({}), /list/);
  assert.match(rejected("turns"), /list/);
  assert.match(rejected(null), /list/);
});

test("an empty transcript is refused, and so is one past the limit", () => {
  assert.match(rejected([]), /at least one/);
  assert.match(rejected(Array.from({ length: MAX_TURNS_PER_SESSION + 1 }, (_, i) => turn(i))), /limited/);
  assert.ok(validateTurns(Array.from({ length: MAX_TURNS_PER_SESSION }, (_, i) => turn(i))).ok);
});

test("a turn that is not an object, or has no id, is refused", () => {
  assert.match(rejected([turn(0), 7]), /Turn 2 must be an object/);
  assert.match(rejected([turn(0, { id: "" })]), /needs an id/);
  assert.match(rejected([turn(0, { id: 3 })]), /needs an id/);
});

test("a role outside user and assistant is refused", () => {
  assert.match(rejected([turn(0, { role: "system" })]), /role/);
});

test("turn indexes must run 1, 2, 3 in order, as the workspace numbers them", () => {
  assert.match(rejected([turn(0), turn(1, { turnIndex: 5 })]), /turnIndex 2/);
});

test("turn text must be a string, or null, within the limit", () => {
  assert.match(rejected([turn(0, { content: 12 })]), /text/);
  assert.match(rejected([turn(0, { content: "x".repeat(MAX_TURN_TEXT_LENGTH + 1) })]), /text/);
  assert.ok(validateTurns([turn(0, { content: null })]).ok);
  assert.ok(validateTurns([turn(0, { content: "x".repeat(MAX_TURN_TEXT_LENGTH) })]).ok);
});

test("tool calls and results must be lists", () => {
  assert.match(rejected([turn(0, { toolCalls: undefined })]), /toolCalls/);
  assert.match(rejected([turn(0, { toolResults: {} })]), /toolCalls/);
});

test("turn ids must be unique", () => {
  assert.match(rejected([turn(0), turn(1, { id: "T0" })]), /unique/);
});

test("the transcript closes only once every assigned rater has submitted", () => {
  assert.equal(transcriptIsClosed({ assignedRaters: 2, submittedRaters: 1 }), false);
  assert.equal(transcriptIsClosed({ assignedRaters: 2, submittedRaters: 2 }), true);
  assert.equal(transcriptIsClosed({ assignedRaters: 1, submittedRaters: 1 }), true);
});

test("a session nobody is assigned to is never closed", () => {
  assert.equal(transcriptIsClosed({ assignedRaters: 0, submittedRaters: 0 }), false);
});
