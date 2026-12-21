import assert from "node:assert/strict";
import { test } from "node:test";
import { buildPatientMap } from "../src/lib/map-graph.ts";
import type { Citation } from "../src/lib/citations.ts";
import type { PatientBundle } from "../src/lib/types.ts";

const bundle = {
  patient_id: "PT9",
  patient: { name: "A B", age: 30, sex: "F", medical_conditions: [] },
  encounters: [
    { event_index: 0, offset_days: -400, metadata: { diagnoses: [{ name: "Malaria" }] }, lab_results: [{ panel_name: "FBC", metrics: [{ name: "Hb", observed_value: 8, is_abnormal: true }] }], imaging_results: [], medications: [{ drug_name: "Artemether" }] },
    { event_index: 1, offset_days: -10, metadata: { diagnoses: [] }, lab_results: [], imaging_results: [], medications: [] },
  ],
  sessions: [
    { session_id: "S-001", offset_days: -200, segments: [{ segment_id: "SEG-01", linked_emr_event_indices: [0, 1], brief: "", photos: [], rubric: null }] },
  ],
} as unknown as PatientBundle;

const opened: Citation = { eventIndex: 0, kind: "lab", position: 0, sessionKey: "PT9_S-001", sessionId: "S-001", segmentId: "SEG-01", turnIndex: 2, how: "opened" };

function map(citations: Citation[] = [], keys: string[] = []) {
  return buildPatientMap(bundle, { citations, conversationKeys: new Set(keys) });
}

test("every encounter, lab, drug and segment becomes a node", () => {
  const kinds = map().nodes.map((n) => n.kind).sort();
  assert.deepEqual(kinds, ["encounter", "encounter", "lab", "medication", "patient", "segment"]);
});

test("encounters run left to right in time", () => {
  const nodes = map().nodes;
  const first = nodes.find((n) => n.id === "encounter:0")!;
  const second = nodes.find((n) => n.id === "encounter:1")!;
  assert.ok(first.x < second.x);
});

test("an abnormal lab is flagged", () => {
  assert.equal(map().nodes.find((n) => n.kind === "lab")?.warn, true);
});

test("a segment citing a later visit gets a future edge", () => {
  const edges = map().edges.filter((e) => e.kind === "linked");
  assert.equal(edges.find((e) => e.to === "encounter:0")?.future, false);
  assert.equal(edges.find((e) => e.to === "encounter:1")?.future, true);
});

test("an opened lab adds an edge from the segment to the lab", () => {
  const edge = map([opened]).edges.find((e) => e.kind === "opened");
  assert.equal(edge?.to, "lab:0:0");
});

test("a segment links to its chat only when the chat exists", () => {
  assert.equal(map().nodes.find((n) => n.kind === "segment")?.href, null);
  assert.equal(map([], ["PT9_S-001"]).nodes.find((n) => n.kind === "segment")?.href, "/chats/PT9_S-001");
});

test("a patient with no encounters still yields a patient node", () => {
  const empty = buildPatientMap({ ...bundle, encounters: [], sessions: [] } as PatientBundle, { citations: [], conversationKeys: new Set() });
  assert.deepEqual(empty.nodes.map((n) => n.kind), ["patient"]);
});
