import assert from "node:assert/strict";
import { test } from "node:test";
import { planAutoAssignments, type AssignableSession } from "../src/lib/assignment.ts";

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
