import assert from "node:assert/strict";
import { test } from "node:test";
import { citationsFor, citationsOf, citingSessions } from "../src/lib/citations.ts";
import { encounterPath, itemAnchor, resolveDocument, sessionKeyOf } from "../src/lib/documents.ts";
import type { ConversationRecord } from "../src/lib/types.ts";

const context = { patientId: "PT7", knownSessionKeys: new Set(["PT7_S-001"]) };

test("encounter links point at the encounter page", () => {
  assert.equal(resolveDocument({ kind: "encounter", ref: "3", label: "Visit" }, context).href, "/patients/PT7/encounters/3");
});

test("a lab link carries the anchor of its position", () => {
  assert.equal(resolveDocument({ kind: "lab", ref: "3:1", label: "FBC" }, context).href, "/patients/PT7/encounters/3#lab-1");
});

test("a prescription anchor is rx", () => {
  assert.equal(itemAnchor("medication", 2), "rx-2");
  assert.equal(resolveDocument({ kind: "medication", ref: "1:2", label: "x" }, context).href, `${encounterPath("PT7", 1)}#rx-2`);
});

test("a profile link goes to the patient", () => {
  assert.equal(resolveDocument({ kind: "profile", ref: "PT7", label: "p" }, context).href, "/patients/PT7");
});

test("a past session without an imported chat has no link", () => {
  assert.equal(resolveDocument({ kind: "session", ref: "S-001", label: "s" }, context).href, "/chats/PT7_S-001");
  assert.equal(resolveDocument({ kind: "session", ref: "S-099", label: "s" }, context).href, null);
});

test("a photo has no link", () => {
  assert.equal(resolveDocument({ kind: "photo", ref: "a.jpg", label: "a" }, context).href, null);
});

const record = {
  patient_id: "PT7",
  session_id: "S-002",
  segments: [{ segment_id: "SEG-01", linked_emr_event_indices: [4] }],
  turns: [
    {
      index: 3,
      role: "assistant",
      segment_id: "SEG-01",
      tool_calls: [{ name: "get_labs", documents: [{ kind: "lab", ref: "4:2", label: "x" }, { kind: "photo", ref: "p.jpg", label: "p" }] }],
    },
  ],
} as unknown as ConversationRecord;

test("citations include linked encounters and opened documents", () => {
  const citations = citationsOf(record);
  assert.deepEqual(citations.map((c) => [c.kind, c.how, c.position]), [["encounter", "linked", null], ["lab", "opened", 2]]);
});

test("photos are not citations of the record", () => {
  assert.equal(citationsOf(record).some((c) => c.kind === ("photo" as string)), false);
});

test("citationsFor narrows to one lab position", () => {
  const citations = citationsOf(record);
  assert.equal(citationsFor(citations, 4, "lab", 2).length, 1);
  assert.equal(citationsFor(citations, 4, "lab", 0).length, 0);
});

test("citingSessions lists each chat once with the messages that opened a document", () => {
  const sessions = citingSessions(citationsOf(record));
  assert.deepEqual(sessions, [{ sessionKey: sessionKeyOf("PT7", "S-002"), sessionId: "S-002", turns: [3] }]);
});
