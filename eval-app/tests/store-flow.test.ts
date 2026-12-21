import assert from "node:assert/strict";
import path from "node:path";
import { before, test } from "node:test";
import { assignRater, unassignRater } from "../src/lib/assignment-service.ts";
import { getConversation, getPatientBundle } from "../src/lib/corpus.ts";
import { recordEdit } from "../src/lib/edit-service.ts";
import { importCorpus } from "../src/lib/import-service.ts";
import { getReviewState, saveRating, submitReview } from "../src/lib/review-service.ts";
import { openSqliteGateway } from "../src/lib/store/sqlite-gateway.ts";
import type { Gateway } from "../src/lib/store/gateway.ts";
import { setValidation, validationsForPatient } from "../src/lib/validation-service.ts";
import type { Doctor } from "../src/lib/types.ts";

const CORPUS = path.resolve(import.meta.dirname, "../corpus");
const KEY = "PT000004_S-034";

function doctor(n: number, role: Doctor["role"] = "clinician"): Doctor {
  return { id: `user-${n}`, raterId: `R00${n}`, email: `d${n}@example.test`, fullName: `Doctor ${n}`, role, isAdmin: role === "admin", isEngineer: role === "engineer", engineerView: false };
}

async function seededGateway(): Promise<Gateway> {
  const gateway = openSqliteGateway(":memory:");
  await importCorpus(gateway, CORPUS);
  for (const d of [doctor(1), doctor(2), doctor(3), doctor(4, "admin")]) {
    await gateway.insert("profiles", { id: d.id, rater_id: d.raterId, email: d.email, full_name: d.fullName, role: d.role, engineer_view: false, created_at: "2026-01-01" });
  }
  return gateway;
}

let gateway: Gateway;
before(async () => {
  gateway = await seededGateway();
});

test("the exported corpus imports patients, encounters and sample chats", async () => {
  assert.ok((await gateway.count("patients")) >= 8);
  assert.ok((await gateway.count("encounters")) > 8);
  assert.ok((await gateway.count("conversations")) >= 8);
});

test("importing twice does not duplicate anything", async () => {
  const before = await gateway.count("encounters");
  await importCorpus(gateway, CORPUS);
  assert.equal(await gateway.count("encounters"), before);
});

test("an edit needs a reason", async () => {
  await assert.rejects(recordEdit(gateway, doctor(1), { entityType: "encounter", entityKey: "PT000004:1", field: "metadata.setting", value: "Clinic", reason: " " }), /why/);
});

test("an edit is stored beside the original, which stays unchanged", async () => {
  const loaded = await getPatientBundle(gateway, "PT000004");
  const original = loaded!.bundle.encounters[0].metadata.setting as string;
  const edit = await recordEdit(gateway, doctor(1), { entityType: "encounter", entityKey: "PT000004:1", field: "metadata.setting", value: `${original} (edited)`, reason: "typo in setting" });
  assert.equal(edit.original, original);
  const raw = await gateway.select("encounters", { patient_id: "PT000004", event_index: 1 });
  assert.equal((raw[0].data as { metadata: { setting: string } }).metadata.setting, original);
  const after = await getPatientBundle(gateway, "PT000004");
  assert.equal(after!.bundle.encounters[0].metadata.setting, `${original} (edited)`);
  assert.equal(after!.edits.get(1)?.["metadata.setting"].by, "R001");
});

test("an edit of a field the record does not have is refused", async () => {
  await assert.rejects(recordEdit(gateway, doctor(1), { entityType: "encounter", entityKey: "PT000004:1", field: "nope.field", value: "x", reason: "because" }), /does not exist/);
});

test("a validation is kept per doctor", async () => {
  await setValidation(gateway, doctor(1), { entityType: "encounter", entityKey: "PT000004:1", status: "valid", comment: "" });
  await setValidation(gateway, doctor(2), { entityType: "encounter", entityKey: "PT000004:1", status: "issue", comment: "wrong date" });
  const mine = await validationsForPatient(gateway, "PT000004", "user-1");
  const entry = mine["encounter|PT000004:1"];
  assert.deepEqual([entry.mine, entry.valid, entry.issue], ["valid", 1, 1]);
});

test("an issue needs a description", async () => {
  await assert.rejects(setValidation(gateway, doctor(1), { entityType: "lab", entityKey: "PT000004:1:0", status: "issue", comment: "" }), /issue/);
});

test("a clinician's view of a chat has no tool_use criteria or tool arguments", async () => {
  const view = await getConversation(gateway, KEY, false);
  const json = JSON.stringify(view!.record);
  assert.doesNotMatch(json, /"category":"tool_use"/);
  const calls = view!.record.turns.flatMap((t) => t.tool_calls ?? []);
  assert.ok(calls.every((c) => c.arguments === undefined));
});

test("an engineer's view of a chat keeps tool arguments", async () => {
  const view = await getConversation(gateway, KEY, true);
  const calls = view!.record.turns.flatMap((t) => t.tool_calls ?? []);
  assert.ok(calls.some((c) => c.arguments !== undefined));
});

test("only an assigned rater may mark a chat", async () => {
  await assert.rejects(saveRating(gateway, doctor(3), KEY, { turnIndex: 0, criterionId: "x", verdict: "met", comment: "" }), /not assigned/);
});

test("a chat takes at most two raters", async () => {
  await assignRater(gateway, KEY, "user-1", "user-4");
  await assignRater(gateway, KEY, "user-2", "user-4");
  await assert.rejects(assignRater(gateway, KEY, "user-3", "user-4"), /already has 2 raters/);
});

test("a rater marks a criterion and the progress counts it", async () => {
  const me = doctor(1);
  const state = await getReviewState(gateway, me, KEY);
  const turn = Number(Object.keys(state.criteria).find((t) => state.criteria[Number(t)].length > 0));
  const criterion = state.criteria[turn][0];
  await saveRating(gateway, me, KEY, { turnIndex: turn, criterionId: criterion.id, verdict: "not_met", comment: "missed it" });
  const after = await getReviewState(gateway, me, KEY);
  assert.equal(after.progress.rated, 1);
  assert.equal(after.ratings[`${turn}:${criterion.id}`].verdict, "not_met");
});

test("a rating on a criterion that did not apply to the message is refused", async () => {
  await assert.rejects(saveRating(gateway, doctor(1), KEY, { turnIndex: 0, criterionId: "NOT-A-CRITERION", verdict: "met", comment: "" }), /did not apply/);
});

test("a review cannot be submitted with unmarked criteria", async () => {
  await assert.rejects(submitReview(gateway, doctor(1), KEY), /still unmarked/);
});

test("an assignment whose rater has started cannot be withdrawn", async () => {
  await assert.rejects(unassignRater(gateway, KEY, "user-1"), /already started/);
});
