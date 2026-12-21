import assert from "node:assert/strict";
import { test } from "node:test";
import { parseBrief } from "../src/lib/brief-parse.ts";
import { flattenClinical, filterClinical } from "../src/lib/clinical-items.ts";
import { agoLabel, categoryLabel, percentOf } from "../src/lib/format.ts";
import { MAX_SEARCH_RESULTS, rankSearch, type SearchEntry } from "../src/lib/search.ts";
import type { Encounter } from "../src/lib/types.ts";

test("a labelled brief splits into its sections", () => {
  const sections = parseBrief("SETTING: At home.\n\nTRANSITION: Then it hurts.");
  assert.deepEqual(sections, [{ label: "SETTING", text: "At home." }, { label: "TRANSITION", text: "Then it hurts." }]);
});

test("text before any label becomes a scenario section", () => {
  assert.deepEqual(parseBrief("Just a story."), [{ label: "SCENARIO", text: "Just a story." }]);
});

test("an empty brief has no sections", () => {
  assert.deepEqual(parseBrief(""), []);
});

test("an unlabelled paragraph joins the section before it", () => {
  assert.equal(parseBrief("SETTING: a\n\nmore")[0].text, "a\n\nmore");
});

test("dates are described relative to the present", () => {
  assert.equal(agoLabel(0), "today");
  assert.equal(agoLabel(-1), "1 day ago");
  assert.equal(agoLabel(-400), "1.1 years ago");
  assert.equal(agoLabel(null), "undated");
  assert.equal(agoLabel(5), "5 days from now");
});

test("percent of nothing is zero", () => {
  assert.equal(percentOf(1, 0), 0);
  assert.equal(percentOf(1, 4), 25);
});

test("category labels are readable", () => {
  assert.equal(categoryLabel("emr_grounding"), "EMR grounding");
});

const entries: SearchEntry[] = [
  { kind: "patient", title: "Mamadou Diallo", subtitle: "", href: "/p/1", haystack: "Mamadou Diallo PT000004 Guinean" },
  { kind: "patient", title: "Aisha Bello", subtitle: "", href: "/p/2", haystack: "Aisha Bello PT000013 Nigerian" },
  { kind: "page", title: "Admin", subtitle: "", href: "/admin", haystack: "Admin" },
];

test("every search word must match", () => {
  assert.deepEqual(rankSearch(entries, "mamadou guinean").map((e) => e.href), ["/p/1"]);
  assert.deepEqual(rankSearch(entries, "mamadou nigerian"), []);
});

test("an empty query lists only pages", () => {
  assert.deepEqual(rankSearch(entries, "  ").map((e) => e.kind), ["page"]);
});

test("results are capped", () => {
  const many = Array.from({ length: 40 }, (_, i): SearchEntry => ({ kind: "chat", title: `Chat ${i}`, subtitle: "", href: `/c/${i}`, haystack: "chat" }));
  assert.equal(rankSearch(many, "chat").length, MAX_SEARCH_RESULTS);
});

const encounter = (index: number, abnormal: boolean): Encounter =>
  ({
    event_index: index,
    offset_days: -index,
    metadata: { setting: "Clinic", diagnoses: [{ name: "Anaemia" }] },
    lab_results: [{ panel_name: "FBC", metrics: [{ name: "Hb", observed_value: 8, is_abnormal: abnormal }] }],
    imaging_results: [],
    medications: [{ drug_name: "Iron" }],
  }) as Encounter;

test("labs flatten across encounters keeping their encounter", () => {
  const items = flattenClinical([{ patientId: "P", patientName: "N", encounters: [encounter(1, true), encounter(2, false)] }], "lab");
  assert.deepEqual(items.map((i) => i.eventIndex), [2, 1]);
});

test("the abnormal filter keeps only abnormal panels", () => {
  const items = flattenClinical([{ patientId: "P", patientName: "N", encounters: [encounter(1, true), encounter(2, false)] }], "lab");
  assert.equal(filterClinical(items, { query: "", abnormalOnly: true }).length, 1);
});

test("the text filter searches the encounter context too", () => {
  const items = flattenClinical([{ patientId: "P", patientName: "N", encounters: [encounter(1, false)] }], "medication");
  assert.equal(filterClinical(items, { query: "anaemia iron", abnormalOnly: false }).length, 1);
  assert.equal(filterClinical(items, { query: "malaria", abnormalOnly: false }).length, 0);
});
