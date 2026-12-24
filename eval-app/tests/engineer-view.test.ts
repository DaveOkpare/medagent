import assert from "node:assert/strict";
import path from "node:path";
import { before, test } from "node:test";
import { importCorpus } from "../src/lib/import-service.ts";
import { getReviewState, saveRating, submitReview } from "../src/lib/review-service.ts";
import { openSqliteGateway } from "../src/lib/store/sqlite-gateway.ts";
import type { Gateway } from "../src/lib/store/gateway.ts";
import { isOptionalFor } from "../src/lib/turn-criteria.ts";
import type { Doctor } from "../src/lib/types.ts";

const KEY = "PT000004_S-034";
const TOOL_USE = "tool_use";

function doctor(n: number, role: Doctor["role"], engineerView = false): Doctor {
  return { id: `user-${n}`, raterId: `R00${n}`, email: `d${n}@example.test`, fullName: `Doctor ${n}`, role, isAdmin: role === "admin", isEngineer: role === "engineer" || engineerView, engineerView };
}

const hidden = doctor(1, "clinician");
const toggledOn = doctor(2, "clinician", true);
const engineer = doctor(3, "engineer");

let gateway: Gateway;
before(async () => {
  gateway = openSqliteGateway(":memory:");
  await importCorpus(gateway, path.resolve(import.meta.dirname, "../corpus"));
  for (const d of [hidden, toggledOn, engineer]) {
    await gateway.insert("profiles", { id: d.id, rater_id: d.raterId, email: d.email, full_name: d.fullName, role: d.role, engineer_view: d.engineerView, created_at: "2026-01-01" });
    await gateway.insert("assignments", { session_key: KEY, user_id: d.id, assigned_by: d.id, assigned_at: "2026-01-02" });
  }
});

async function criteriaOf(who: Doctor) {
  const state = await getReviewState(gateway, who, KEY);
  return { state, all: Object.entries(state.criteria).flatMap(([turn, list]) => list.map((criterion) => ({ turn: Number(turn), criterion }))) };
}

test("a doctor with the engineering checks off sees no tool_use criterion", async () => {
  const { all } = await criteriaOf(hidden);
  assert.ok(all.length > 0);
  assert.equal(all.some(({ criterion }) => criterion.category === TOOL_USE), false);
});

test("the same doctor with them switched on sees the tool_use criteria", async () => {
  const { all } = await criteriaOf(toggledOn);
  assert.ok(all.some(({ criterion }) => criterion.category === TOOL_USE));
});

test("switching them on does not raise what must be marked to submit", async () => {
  const off = await criteriaOf(hidden);
  const on = await criteriaOf(toggledOn);
  assert.equal(on.state.progress.total, off.state.progress.total);
});

test("a doctor with them on can mark one, and it does not count towards submitting", async () => {
  const { all, state } = await criteriaOf(toggledOn);
  const tool = all.find(({ criterion }) => criterion.category === TOOL_USE)!;
  await saveRating(gateway, toggledOn, KEY, { turnIndex: tool.turn, criterionId: tool.criterion.id, verdict: "met", comment: "called once" });
  const after = await getReviewState(gateway, toggledOn, KEY);
  assert.equal(after.ratings[`${tool.turn}:${tool.criterion.id}`].verdict, "met");
  assert.equal(after.progress.rated, 0);
  assert.equal(after.progress.total, state.progress.total);
});

test("a doctor with them off cannot mark a tool_use criterion", async () => {
  const tool = (await criteriaOf(toggledOn)).all.find(({ criterion }) => criterion.category === TOOL_USE)!;
  await assert.rejects(saveRating(gateway, hidden, KEY, { turnIndex: tool.turn, criterionId: tool.criterion.id, verdict: "met", comment: "" }), /did not apply/);
});

test("for an engineer the tool_use criteria are required", async () => {
  const { state, all } = await criteriaOf(engineer);
  assert.equal(state.progress.total, all.length);
});

test("a doctor can submit after marking only the required criteria", async () => {
  const { all } = await criteriaOf(toggledOn);
  for (const { turn, criterion } of all.filter(({ criterion }) => criterion.category !== TOOL_USE)) {
    await saveRating(gateway, toggledOn, KEY, { turnIndex: turn, criterionId: criterion.id, verdict: "met", comment: "" });
  }
  await submitReview(gateway, toggledOn, KEY);
  assert.ok((await getReviewState(gateway, toggledOn, KEY)).submittedAt);
});

test("only an engineer must mark the engineering checks", () => {
  assert.equal(isOptionalFor("clinician", TOOL_USE), true);
  assert.equal(isOptionalFor("admin", TOOL_USE), true);
  assert.equal(isOptionalFor("engineer", TOOL_USE), false);
  assert.equal(isOptionalFor("clinician", "safety"), false);
});
