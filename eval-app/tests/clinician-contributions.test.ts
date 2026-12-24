import assert from "node:assert/strict";
import Database from "better-sqlite3";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { before, test } from "node:test";
import { addTurn, deleteAddedTurn, updateAddedTurn } from "../src/lib/added-turn-service.ts";
import { addedTurnIndex } from "../src/lib/added-turns.ts";
import { exportContributionRows } from "../src/lib/contributions-export.ts";
import { getConversation } from "../src/lib/corpus.ts";
import { recordEdit } from "../src/lib/edit-service.ts";
import { importCorpus } from "../src/lib/import-service.ts";
import { addCustomCriterion, saveRating } from "../src/lib/review-service.ts";
import { openSqliteGateway } from "../src/lib/store/sqlite-gateway.ts";
import type { Gateway } from "../src/lib/store/gateway.ts";
import type { Doctor } from "../src/lib/types.ts";

const KEY = "PT000004_S-034";

function doctor(n: number, role: Doctor["role"] = "clinician"): Doctor {
  return { id: `user-${n}`, raterId: `R00${n}`, email: `d${n}@example.test`, fullName: `Doctor ${n}`, role, isAdmin: role === "admin", isEngineer: role === "engineer", engineerView: false };
}

const first = doctor(1);
const second = doctor(2);
const outsider = doctor(3);
let gateway: Gateway;

before(async () => {
  gateway = openSqliteGateway(":memory:");
  await importCorpus(gateway, path.resolve(import.meta.dirname, "../corpus"));
  for (const d of [first, second, outsider]) {
    await gateway.insert("profiles", { id: d.id, rater_id: d.raterId, email: d.email, full_name: d.fullName, role: d.role, engineer_view: false, created_at: "2026-01-01" });
  }
  for (const d of [first, second]) await gateway.insert("assignments", { session_key: KEY, user_id: d.id, assigned_by: d.id, assigned_at: "2026-01-02" });
});

const say = (content: string, afterTurnIndex = 0) => ({ afterTurnIndex, role: "assistant", content, reason: "the reply was missing" });

test("a message a doctor adds is stored tagged clinician_added, with who and why", async () => {
  const row = await addTurn(gateway, first, KEY, say("Please go to the clinic today."));
  assert.equal(row.origin, "clinician_added");
  assert.equal(row.rater_id, "R001");
  assert.equal(row.reason, "the reply was missing");
  assert.equal(row.turn_index, addedTurnIndex(row.seq));
});

test("it appears in the chat right after the message it follows, and the corpus is untouched", async () => {
  const view = await getConversation(gateway, KEY, true);
  const turns = view!.record.turns;
  assert.equal(turns[1].content, "Please go to the clinic today.");
  assert.equal(turns[1].added?.authorRaterId, "R001");
  assert.equal(turns[0].added, undefined);
  const stored = await gateway.select("conversations", { session_key: KEY });
  assert.ok(stored[0].record.turns.every((t) => t.added === undefined));
});

test("the other doctor sees it too, but cannot reword it", async () => {
  const [row] = await gateway.select("added_turns", { session_key: KEY });
  await assert.rejects(updateAddedTurn(gateway, second, KEY, row.turn_index, { content: "x", reason: "because" }), /Only its author/);
});

test("someone not assigned cannot add a message", async () => {
  await assert.rejects(addTurn(gateway, outsider, KEY, say("hi")), /assigned/);
});

test("the anchor must exist, the reason is required and the text too", async () => {
  await assert.rejects(addTurn(gateway, first, KEY, say("x", 999)), /does not exist/);
  await assert.rejects(addTurn(gateway, first, KEY, { ...say("x"), reason: "" }), /why/i);
  await assert.rejects(addTurn(gateway, first, KEY, say("   ")), /Write the message/);
});

test("the author can reword it until someone builds on it", async () => {
  const [row] = await gateway.select("added_turns", { session_key: KEY });
  await updateAddedTurn(gateway, first, KEY, row.turn_index, { content: "Please see a doctor today.", reason: "clearer" });
  const [after] = await gateway.select("added_turns", { session_key: KEY });
  assert.equal(after.content, "Please see a doctor today.");
  assert.equal(after.reason, "clearer");
});

test("a criterion can be added to an added message, tagged clinician_added", async () => {
  const [row] = await gateway.select("added_turns", { session_key: KEY });
  const criterion = await addCustomCriterion(gateway, first, KEY, { turnIndex: row.turn_index, text: "Says to go the same day.", weight: 5 });
  assert.equal(criterion.origin, "clinician_added");
  await saveRating(gateway, first, KEY, { turnIndex: row.turn_index, criterionId: criterion.id, verdict: "met", comment: "" });
});

test("once the other doctor has marked something on it, it is fixed", async () => {
  const [row] = await gateway.select("added_turns", { session_key: KEY });
  const [mine] = await gateway.select("custom_criteria", { session_key: KEY, turn_index: row.turn_index });
  await saveRating(gateway, second, KEY, { turnIndex: row.turn_index, criterionId: mine.id, verdict: "met", comment: "" });
  await assert.rejects(updateAddedTurn(gateway, first, KEY, row.turn_index, { content: "y", reason: "because" }), /can no longer be reworded/);
  await assert.rejects(deleteAddedTurn(gateway, first, KEY, row.turn_index), /can no longer be removed/);
  await gateway.remove("turn_ratings", { session_key: KEY, user_id: second.id });
});

test("removing an added message takes the author's own criteria and marks with it", async () => {
  const [row] = await gateway.select("added_turns", { session_key: KEY });
  await deleteAddedTurn(gateway, first, KEY, row.turn_index);
  assert.equal(await gateway.count("added_turns", { session_key: KEY }), 0);
  assert.equal(await gateway.count("custom_criteria", { session_key: KEY, turn_index: row.turn_index }), 0);
  assert.equal(await gateway.count("turn_ratings", { session_key: KEY, turn_index: row.turn_index }), 0);
});

test("a message cannot be removed while another is written after it", async () => {
  const one = await addTurn(gateway, first, KEY, say("one"));
  await addTurn(gateway, first, KEY, { afterTurnIndex: one.turn_index, role: "user", content: "two", reason: "follow-up" });
  await assert.rejects(deleteAddedTurn(gateway, first, KEY, one.turn_index), /can no longer be removed/);
});

async function firstCriterionId(): Promise<string> {
  const view = await getConversation(gateway, KEY, false);
  return view!.record.segments[0].rubric.ai_agent.find((c) => c.category !== "tool_use" && c.origin !== "code")!.id;
}

test("rewording a corpus criterion is a correction tagged clinician_edit and linked to the original", async () => {
  const id = await firstCriterionId();
  const edit = await recordEdit(gateway, first, { entityType: "criterion", entityKey: `${KEY}#${id}`, field: "title", value: "A clearer title", reason: "ambiguous" });
  assert.equal(edit.origin, "clinician_edit");
  assert.equal(edit.entity_key, `${KEY}#${id}`);
  assert.notEqual(edit.original, edit.edited);
  const view = await getConversation(gateway, KEY, false);
  assert.equal(view!.record.segments[0].rubric.ai_agent.find((c) => c.id === id)!.title, "A clearer title");
  const stored = await gateway.select("conversations", { session_key: KEY });
  assert.notEqual(stored[0].record.segments[0].rubric.ai_agent.find((c) => c.id === id)!.title, "A clearer title");
});

test("a criterion's weight must stay a whole number from -10 to 10, not 0", async () => {
  const id = await firstCriterionId();
  for (const value of [0, 11, 2.5]) {
    await assert.rejects(recordEdit(gateway, first, { entityType: "criterion", entityKey: `${KEY}#${id}`, field: "weight", value, reason: "check" }), /Weight must be/);
  }
});

test("a criterion the other rater has marked cannot be reworded", async () => {
  const view = await getConversation(gateway, KEY, false);
  const turn = view!.record.turns.find((t) => t.rubric_verdicts.length > 0 && t.role === "assistant")!;
  const verdict = turn.rubric_verdicts.find((v) => view!.record.segments[0].rubric.ai_agent.some((c) => c.id === v.criterion_id && c.category !== "tool_use" && c.origin !== "code"))!;
  await saveRating(gateway, second, KEY, { turnIndex: turn.index, criterionId: verdict.criterion_id, verdict: "met", comment: "" });
  await assert.rejects(recordEdit(gateway, first, { entityType: "criterion", entityKey: `${KEY}#${verdict.criterion_id}`, field: "title", value: "Changed", reason: "check" }), /already marked/);
});

test("a tool_use criterion cannot be reworded by someone who cannot see it", async () => {
  const view = await getConversation(gateway, KEY, true);
  const tool = view!.record.segments[0].rubric.ai_agent.find((c) => c.category === "tool_use" && c.origin !== "code")!;
  await assert.rejects(recordEdit(gateway, first, { entityType: "criterion", entityKey: `${KEY}#${tool.id}`, field: "title", value: "Changed", reason: "check" }), /does not exist/);
});

test("everything doctors wrote is in one export, each row tagged by origin", async () => {
  await addCustomCriterion(gateway, first, KEY, { turnIndex: 0, text: "Greets the patient.", weight: 3 });
  const rows = await exportContributionRows(gateway);
  const kinds = new Set(rows.map((r) => `${r.kind}:${r.origin}`));
  assert.ok(kinds.has("message:clinician_added"));
  assert.ok(kinds.has("criterion:clinician_added"));
  assert.ok(kinds.has("edit:clinician_edit"));
  const edit = rows.find((r) => r.kind === "edit")!;
  assert.match(edit.entity_key, /^criterion:/);
  assert.notEqual(edit.original, "");
});

test("a database from before the origin tag gains the column and keeps its rows", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "old-db-")), "old.db");
  const old = new Database(file);
  old.exec("CREATE TABLE record_edits (id TEXT NOT NULL, scope TEXT NOT NULL, entity_type TEXT NOT NULL, entity_key TEXT NOT NULL, field TEXT NOT NULL, original TEXT NOT NULL, edited TEXT NOT NULL, reason TEXT NOT NULL, user_id TEXT NOT NULL, rater_id TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (id));");
  old.exec("INSERT INTO record_edits VALUES ('e1','PT1','encounter','PT1:0','f','\"a\"','\"b\"','why','u','R001','2026-01-01')");
  old.close();
  const upgraded = openSqliteGateway(file);
  const [row] = await upgraded.select("record_edits");
  assert.equal(row.origin, "clinician_edit");
  assert.equal(await upgraded.count("added_turns"), 0);
});
