import assert from "node:assert/strict";
import { test } from "node:test";
import { offsetLabel, parseOffsetDays } from "../src/lib/date-offsets.ts";

test("offsets in every unit convert to signed days", () => {
  assert.equal(parseOffsetDays("-3 days"), -3);
  assert.equal(parseOffsetDays("-2 weeks"), -14);
  assert.equal(parseOffsetDays("-18 months"), -540);
  assert.equal(parseOffsetDays("-1.4 years"), -511);
  assert.equal(parseOffsetDays("+2 weeks"), 14);
});

test("the corpus orders -1.4 years before -17 months, and so does this", () => {
  assert.ok((parseOffsetDays("-1.4 years") ?? 0) < (parseOffsetDays("-17 months") ?? 0));
});

test("now-words are zero", () => {
  for (const word of ["now", "today", "Current", "0", " present "]) assert.equal(parseOffsetDays(word), 0);
});

test("unparseable, empty and missing offsets are null", () => {
  for (const bad of ["", "soon", "-2 fortnights", "months", null, undefined]) assert.equal(parseOffsetDays(bad), null);
});

test("axis labels pick a readable unit", () => {
  assert.equal(offsetLabel(0), "now");
  assert.equal(offsetLabel(-14), "-2 wk");
  assert.equal(offsetLabel(-240), "-8 mo");
  assert.equal(offsetLabel(-730), "-2 y");
  assert.equal(offsetLabel(-913), "-2.5 y");
});
