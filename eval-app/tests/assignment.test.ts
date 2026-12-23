import assert from "node:assert/strict";
import { test } from "node:test";
import {
  EVAL_COHORT,
  isTrainingOpen,
  pickNextSession,
  planAutoAssignments,
  TRAIN_COHORT,
  type AssignableSession,
  type CohortSession,
} from "../src/lib/assignment.ts";

function loadsOf(plan: { sessionId: string; raterId: string }[], raterIds: string[]): number[] {
  return raterIds.map((id) => plan.filter((a) => a.raterId === id).length);
}

test("every session gets two distinct raters", () => {
  const sessions: AssignableSession[] = ["S1", "S2", "S3"].map((sessionId) => ({ sessionId, assigned: [] }));
  const { assignments, shortfalls } = planAutoAssignments(sessions, ["R001", "R002", "R003"]);
  assert.equal(shortfalls.length, 0);
  for (const { sessionId } of sessions) {
    const raters = assignments.filter((a) => a.sessionId === sessionId).map((a) => a.raterId);
    assert.equal(raters.length, 2);
    assert.equal(new Set(raters).size, 2);
  }
});

test("loads stay within one of each other", () => {
  const raterIds = ["R001", "R002", "R003", "R004", "R005"];
  const sessions = Array.from({ length: 11 }, (_, i) => ({ sessionId: `S${i}`, assigned: [] as string[] }));
  const loads = loadsOf(planAutoAssignments(sessions, raterIds).assignments, raterIds);
  assert.equal(loads.reduce((a, b) => a + b, 0), 22);
  assert.ok(Math.max(...loads) - Math.min(...loads) <= 1, `unbalanced: ${loads}`);
});

test("existing assignments count towards load and are never duplicated", () => {
  const sessions: AssignableSession[] = [
    { sessionId: "S1", assigned: ["R001", "R002"] },
    { sessionId: "S2", assigned: ["R001"] },
  ];
  const { assignments } = planAutoAssignments(sessions, ["R001", "R002", "R003"]);
  // S1 is full. S2 needs one more and R001 is already on it; R003 (load 0) beats R002 (load 1).
  assert.deepEqual(assignments, [{ sessionId: "S2", raterId: "R003" }]);
});

test("a session with only one rater available is reported as a shortfall", () => {
  const { assignments, shortfalls } = planAutoAssignments([{ sessionId: "S1", assigned: [] }], ["R001"]);
  assert.equal(assignments.length, 1);
  assert.deepEqual(shortfalls, [{ sessionId: "S1", missing: 1 }]);
});

test("no raters and no sessions are both safe", () => {
  assert.deepEqual(planAutoAssignments([{ sessionId: "S1", assigned: [] }], []), {
    assignments: [],
    shortfalls: [{ sessionId: "S1", missing: 2 }],
  });
  assert.deepEqual(planAutoAssignments([], ["R001", "R002"]), { assignments: [], shortfalls: [] });
});

test("ids of raters not in the roster do not skew loads", () => {
  const { assignments } = planAutoAssignments([{ sessionId: "S1", assigned: ["GONE"] }], ["R001", "R002"]);
  assert.deepEqual(assignments, [{ sessionId: "S1", raterId: "R001" }]);
});

test("every session gets a first rater before any gets a second", () => {
  const sessions: AssignableSession[] = ["S1", "S2", "S3"].map((sessionId) => ({ sessionId, assigned: [] }));
  const { assignments } = planAutoAssignments(sessions, ["R001", "R002", "R003"]);
  const firstSecondRaterAt = assignments.findIndex((a) => assignments.some((b) => b !== a && b.sessionId === a.sessionId && assignments.indexOf(b) < assignments.indexOf(a)));
  const sessionsCoveredBefore = new Set(assignments.slice(0, firstSecondRaterAt).map((a) => a.sessionId));
  assert.equal(sessionsCoveredBefore.size, 3);
});

function cohortSession(sessionId: string, cohort: string, assigned: string[] = [], submitted: string[] = []): CohortSession {
  return { sessionId, cohort, assigned, submitted };
}

test("training opens only when every evaluation session has two submissions", () => {
  assert.equal(isTrainingOpen([cohortSession("E1", EVAL_COHORT, ["a", "b"], ["a"])]), false);
  assert.equal(isTrainingOpen([cohortSession("E1", EVAL_COHORT, ["a", "b"], ["a", "b"]), cohortSession("T1", TRAIN_COHORT)]), true);
});

test("training is open when there is no evaluation session to wait for", () => {
  assert.equal(isTrainingOpen([]), true);
  assert.equal(isTrainingOpen([cohortSession("T1", TRAIN_COHORT)]), true);
});

test("the next session is an unclaimed one, ahead of any that needs a second rater", () => {
  const sessions = [cohortSession("S1", EVAL_COHORT, ["a"], ["a"]), cohortSession("S2", EVAL_COHORT)];
  assert.equal(pickNextSession(sessions, "b"), "S2");
});

test("with none unclaimed, a session already scored comes before one merely claimed", () => {
  const sessions = [cohortSession("S1", EVAL_COHORT, ["a"]), cohortSession("S2", EVAL_COHORT, ["a"], ["a"])];
  assert.equal(pickNextSession(sessions, "b"), "S2");
});

test("the next session skips full ones and ones the rater is on, and is null when none is left", () => {
  const sessions = [cohortSession("S1", EVAL_COHORT, ["a", "b"]), cohortSession("S2", EVAL_COHORT, ["c", "d"]), cohortSession("S3", EVAL_COHORT, ["b"])];
  assert.equal(pickNextSession(sessions, "b"), null);
  assert.equal(pickNextSession([], "b"), null);
});
