import assert from "node:assert/strict";
import path from "node:path";
import { beforeEach, test } from "node:test";
import { EVAL_COHORT, MAX_OPEN_ASSIGNMENTS, TRAIN_COHORT } from "../src/lib/assignment.ts";
import {
  assignRater,
  autoAssign,
  claimChatAsAdmin,
  claimNextEvalChat,
  claimNextTrainChat,
  claimOptionsFor,
} from "../src/lib/assignment-service.ts";
import { importCorpus } from "../src/lib/import-service.ts";
import { openSqliteGateway } from "../src/lib/store/sqlite-gateway.ts";
import type { Gateway } from "../src/lib/store/gateway.ts";
import type { Doctor } from "../src/lib/types.ts";

const CORPUS = path.resolve(import.meta.dirname, "../corpus");
const EVAL_PATIENTS = ["PT000004", "PT000013"];

function doctor(n: number, role: Doctor["role"] = "clinician"): Doctor {
  return { id: `user-${n}`, raterId: `R00${n}`, email: `d${n}@example.test`, fullName: `Doctor ${n}`, role, isAdmin: role === "admin", isEngineer: false, engineerView: false };
}

async function cohortOf(gateway: Gateway, sessionKey: string): Promise<string> {
  const [conversation] = await gateway.select("conversations", { session_key: sessionKey }, { columns: ["patient_id"] });
  const [patient] = await gateway.select("patients", { patient_id: conversation.patient_id }, { columns: ["cohort"] });
  return patient.cohort;
}

async function submit(gateway: Gateway, sessionKey: string, who: Doctor): Promise<void> {
  await gateway.insert("submissions", { session_key: sessionKey, user_id: who.id, rater_id: who.raterId, submitted_at: "2026-01-02" });
}

async function evalKeys(gateway: Gateway): Promise<string[]> {
  const rows = await gateway.select("conversations", {}, { columns: ["session_key", "patient_id"] });
  return rows.filter((row) => EVAL_PATIENTS.includes(row.patient_id)).map((row) => row.session_key);
}

let gateway: Gateway;
beforeEach(async () => {
  gateway = openSqliteGateway(":memory:");
  await importCorpus(gateway, CORPUS);
  await gateway.update("patients", { patient_id: EVAL_PATIENTS }, { cohort: EVAL_COHORT });
  for (const d of [doctor(1), doctor(2), doctor(3), doctor(4, "admin")]) {
    await gateway.insert("profiles", { id: d.id, rater_id: d.raterId, email: d.email, full_name: d.fullName, role: d.role, engineer_view: false, created_at: "2026-01-01" });
  }
});

test("a doctor's next chat is an evaluation chat, never a training one", async () => {
  const key = await claimNextEvalChat(gateway, doctor(1));
  assert.equal(await cohortOf(gateway, key), EVAL_COHORT);
});

test("every evaluation chat gets a first doctor before any gets a second", async () => {
  const first = await claimNextEvalChat(gateway, doctor(1));
  const second = await claimNextEvalChat(gateway, doctor(2));
  assert.notEqual(first, second);
  const third = await claimNextEvalChat(gateway, doctor(1));
  assert.equal(third, second);
});

test("a chat already scored by one doctor is offered before one that is only claimed", async () => {
  const [a, b] = await evalKeys(gateway);
  await gateway.insert("assignments", { session_key: a, user_id: "user-1", assigned_by: "user-1", assigned_at: "2026-01-02" });
  await gateway.insert("assignments", { session_key: b, user_id: "user-2", assigned_by: "user-2", assigned_at: "2026-01-02" });
  await submit(gateway, b, doctor(2));
  assert.equal(await claimNextEvalChat(gateway, doctor(3)), b);
});

test("a doctor is never given a chat they are already on", async () => {
  await claimNextEvalChat(gateway, doctor(1));
  await claimNextEvalChat(gateway, doctor(1));
  await assert.rejects(claimNextEvalChat(gateway, doctor(1)), /No chat is left/);
});

test("training chats stay closed until every evaluation chat has two submitted reviews", async () => {
  await assert.rejects(claimNextTrainChat(gateway, doctor(3)), /open once every evaluation chat/);
  const [a, b] = await evalKeys(gateway);
  for (const key of [a, b]) await submit(gateway, key, doctor(1));
  assert.equal((await claimOptionsFor(gateway, doctor(3))).trainingOpen, false);
  await submit(gateway, a, doctor(2));
  await assert.rejects(claimNextTrainChat(gateway, doctor(3)), /open once every evaluation chat/);
});

test("training chats open once evaluation has been scored twice over", async () => {
  for (const key of await evalKeys(gateway)) {
    await submit(gateway, key, doctor(1));
    await submit(gateway, key, doctor(2));
  }
  const options = await claimOptionsFor(gateway, doctor(3));
  assert.equal(options.trainingOpen, true);
  assert.equal(options.evalScoredTwice, options.evalTotal);
  assert.equal(await cohortOf(gateway, await claimNextTrainChat(gateway, doctor(3))), TRAIN_COHORT);
});

test("an admin's review does not count towards the two doctors that open training", async () => {
  for (const key of await evalKeys(gateway)) {
    await submit(gateway, key, doctor(1));
    await submit(gateway, key, doctor(4, "admin"));
  }
  assert.equal((await claimOptionsFor(gateway, doctor(3))).trainingOpen, false);
});

test("with no evaluation chats at all, training chats are open", async () => {
  await gateway.update("patients", { patient_id: EVAL_PATIENTS }, { cohort: TRAIN_COHORT });
  assert.equal((await claimOptionsFor(gateway, doctor(3))).trainingOpen, true);
});

test("a doctor cannot hold more than the open limit, and submitting frees a place", async () => {
  await gateway.update("patients", { patient_id: EVAL_PATIENTS }, { cohort: TRAIN_COHORT });
  const held: string[] = [];
  for (let i = 0; i < MAX_OPEN_ASSIGNMENTS; i += 1) held.push(await claimNextTrainChat(gateway, doctor(1)));
  assert.equal((await claimOptionsFor(gateway, doctor(1))).atLimit, true);
  await assert.rejects(claimNextTrainChat(gateway, doctor(1)), /Finish and submit/);
  await submit(gateway, held[0], doctor(1));
  assert.ok(await claimNextTrainChat(gateway, doctor(1)));
});

test("admins are sent to the Chats page instead of taking a queue", async () => {
  await assert.rejects(claimNextEvalChat(gateway, doctor(4, "admin")), /any chat/);
});

test("an admin can take any chat, repeatedly, without using one of the two doctor places", async () => {
  const [key] = await evalKeys(gateway);
  const admin = doctor(4, "admin");
  await claimChatAsAdmin(gateway, admin, key);
  await claimChatAsAdmin(gateway, admin, key);
  assert.equal(await gateway.count("assignments", { session_key: key, user_id: admin.id }), 1);
  await assignRater(gateway, key, "user-1", admin.id);
  await assignRater(gateway, key, "user-2", admin.id);
  await assert.rejects(assignRater(gateway, key, "user-3", admin.id), /already has 2 raters/);
});

test("an admin cannot take a chat that does not exist", async () => {
  await assert.rejects(claimChatAsAdmin(gateway, doctor(4, "admin"), "PT999999_S-001"), /not found/);
});

test("automatic assignment covers evaluation chats only and leaves training to the doctors", async () => {
  const { created } = await autoAssign(gateway, "user-4");
  const evalChats = await evalKeys(gateway);
  assert.equal(created, evalChats.length * 2);
  for (const row of await gateway.select("assignments")) assert.ok(evalChats.includes(row.session_key));
});
