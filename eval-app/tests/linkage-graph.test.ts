import assert from "node:assert/strict";
import { test } from "node:test";
import { buildLinkageGraph, laneTops, packRows, type LaneId } from "../src/lib/linkage-graph.ts";
import type { PatientBundle } from "../src/lib/types.ts";

const criterion = (id: string, category: string) => ({ id, title: id, category, match_criteria: "m", weight: 5 });

function segment(id: string, extra: Record<string, unknown> = {}) {
  return { segment_id: id, brief: "", photos: [], rubric: null, linked_emr_event_indices: [], linked_past_session_ids: [], ...extra };
}

const bundle = {
  patient_id: "PT9",
  patient: { name: "Ada Obi", age: 40, sex: "F", medical_conditions: ["Hypertension"], expected_num_encounters: 2 },
  planned_events: [
    { event_index: 1, planned_date_offset: "-12 months", care_setting: "Clinic", is_condition_related: true, linked_condition: "Hypertension" },
    { event_index: 2, planned_date_offset: "-1 months", care_setting: "ED", is_condition_related: true, linked_condition: "Malaria" },
    { event_index: 3, planned_date_offset: "-2 weeks", care_setting: "Clinic", is_condition_related: false, linked_condition: null },
  ],
  encounters: [
    { event_index: 1, offset_days: -360, metadata: { diagnoses: [{ name: "Hypertension" }] }, lab_results: [{ panel_name: "FBC", metrics: [{ name: "Hb", observed_value: 8, is_abnormal: true }] }], imaging_results: [{ modality: "X-ray" }], medications: [{ drug_name: "Amlodipine" }] },
    { event_index: 2, offset_days: -30, metadata: { diagnoses: [] }, lab_results: [], imaging_results: [], medications: [] },
    { event_index: 9, offset_days: -5, metadata: { diagnoses: [] }, lab_results: [], imaging_results: [], medications: [] },
  ],
  sessions: [
    { session_id: "S-001", date_offset: "-6 months", offset_days: -180, segments: [segment("SEG-01", { linked_emr_event_indices: [1, 2, 77], specific_condition_name: "Malaria", rubric: { ai_agent: [criterion("SEG-01:O1", "safety"), criterion("SEG-01:O2", "tool_use")], user_agent: [] } })] },
    { session_id: "S-002", date_offset: "-1 months", offset_days: -30, segments: [segment("SEG-01", { linked_past_session_ids: ["S-001", "S-003", "S-002", "S-404"] })] },
    { session_id: "S-003", date_offset: "-10 days", offset_days: -10, segments: [] },
  ],
} as unknown as PatientBundle;

const options = { conversationKeys: new Set(["PT9_S-001"]), includeEngineerCriteria: false };
const graph = buildLinkageGraph(bundle, options);
const codes = graph.issues.map((i) => i.code);

test("every kind of record becomes a node", () => {
  const kinds = new Set(graph.nodes.map((n) => n.kind));
  for (const kind of ["patient", "condition", "event", "encounter", "finding", "session", "segment", "rubric"]) assert.ok(kinds.has(kind as never), kind);
});

test("diagnoses, labs, imaging and drugs hang off their visit", () => {
  const found = graph.edges.filter((e) => e.kind === "found" && e.from === "encounter:1");
  assert.equal(found.length, 4);
});

test("an abnormal lab is flagged and a normal finding is not", () => {
  assert.equal(graph.nodes.find((n) => n.id === "finding:1:lab:0")?.warn, true);
  assert.equal(graph.nodes.find((n) => n.id === "finding:1:medication:0")?.warn, false);
});

test("a planned event links to the visit that realised it", () => {
  assert.ok(graph.edges.some((e) => e.kind === "realises" && e.from === "event:1" && e.to === "encounter:1"));
});

test("a visit with no planned event, and an event with no visit, are both reported", () => {
  assert.ok(codes.includes("encounter_without_event"));
  assert.ok(codes.includes("event_without_encounter"));
});

test("a segment citing a visit that does not exist is reported as dangling", () => {
  assert.ok(codes.includes("dangling_emr_ref"));
});

test("a segment citing a visit dated after its chat gets a future edge and an error", () => {
  const edges = graph.edges.filter((e) => e.kind === "cites_emr");
  assert.equal(edges.find((e) => e.to === "encounter:1")?.future, false);
  assert.equal(edges.find((e) => e.to === "encounter:2")?.future, true);
  assert.ok(codes.includes("future_emr_ref"));
});

test("past-session references are checked for existence, order and self-citation", () => {
  assert.ok(codes.includes("dangling_session_ref"));
  assert.ok(codes.includes("future_session_ref"));
  assert.ok(codes.includes("self_session_ref"));
  const cites = graph.edges.filter((e) => e.kind === "cites_session");
  assert.equal(cites.find((e) => e.to === "session:S-001")?.future, false);
  assert.equal(cites.find((e) => e.to === "session:S-003")?.future, true);
});

test("a record that breaks a reference rule is marked on the graph", () => {
  assert.equal(graph.nodes.find((n) => n.id === "segment:S-001:SEG-01")?.warn, true);
});

test("a condition off the long-term list is drawn dashed, a listed one is not", () => {
  const conditions = graph.nodes.filter((n) => n.kind === "condition");
  assert.equal(conditions.find((n) => n.label === "Hypertension")?.dashed, false);
  assert.equal(conditions.find((n) => n.label === "Malaria")?.dashed, true);
});

test("an event or segment links to its condition, and unrelated events do not", () => {
  const about = graph.edges.filter((e) => e.kind === "about");
  assert.equal(about.length, 2);
  assert.ok(graph.edges.some((e) => e.kind === "discusses" && e.from === "segment:S-001:SEG-01"));
});

test("engineer-only criteria are left out of the rubrics unless asked for", () => {
  assert.equal(graph.nodes.filter((n) => n.kind === "rubric").length, 1);
  assert.equal(buildLinkageGraph(bundle, { ...options, includeEngineerCriteria: true }).nodes.filter((n) => n.kind === "rubric").length, 2);
});

test("a session links to its conversation only when one is imported", () => {
  assert.equal(graph.nodes.find((n) => n.id === "session:S-001")?.href, "/chats/PT9_S-001");
  assert.equal(graph.nodes.find((n) => n.id === "session:S-002")?.href, null);
});

test("older records sit to the left of newer ones", () => {
  const x = (id: string) => graph.nodes.find((n) => n.id === id)!.x;
  assert.ok(x("encounter:1") < x("encounter:2"));
  assert.ok(x("session:S-001") < x("session:S-003"));
});

test("nodes in one lane never overlap", () => {
  for (const lane of graph.lanes) {
    const inLane = graph.nodes.filter((n) => n.lane === lane.id);
    for (const a of inLane) {
      for (const b of inLane) {
        if (a.id === b.id || a.y !== b.y) continue;
        assert.ok(a.x + a.width <= b.x || b.x + b.width <= a.x, `${a.id} overlaps ${b.id}`);
      }
    }
  }
});

test("a patient with no records at all still builds", () => {
  const empty = { patient_id: "P0", patient: { name: "Nobody", age: 1, sex: "M" }, planned_events: [], encounters: [], sessions: [] } as unknown as PatientBundle;
  const result = buildLinkageGraph(empty, options);
  assert.deepEqual(result.nodes.map((n) => n.kind), ["patient"]);
  assert.deepEqual(result.lanes, []);
  assert.equal(result.issues.length, 0);
});

test("packRows puts overlapping items in separate rows and reuses a free row", () => {
  const rows = packRows([{ id: "a", x: 0, width: 30 }, { id: "b", x: 10, width: 30 }, { id: "c", x: 50, width: 30 }]);
  assert.equal(rows.get("a"), 0);
  assert.equal(rows.get("b"), 1);
  assert.equal(rows.get("c"), 0);
});

test("hiding a lane pulls the lanes below it up", () => {
  const lanes = graph.lanes;
  const all = laneTops(lanes, new Set<LaneId>());
  const hidden = laneTops(lanes, new Set<LaneId>(["findings"]));
  const findings = lanes.find((l) => l.id === "findings")!;
  assert.equal(hidden.tops.has("findings"), false);
  assert.equal(all.tops.get("sessions")! - hidden.tops.get("sessions")!, findings.height);
  assert.equal(all.height - hidden.height, findings.height);
});
