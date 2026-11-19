import assert from "node:assert/strict";
import { test } from "node:test";
import { escapeCsvField, toCsv } from "../src/lib/csv.ts";

test("plain fields are written as they are", () => {
  assert.equal(escapeCsvField("abc"), "abc");
  assert.equal(escapeCsvField(7), "7");
  assert.equal(escapeCsvField(-0.5), "-0.5");
});

test("null and undefined become empty fields", () => {
  assert.equal(escapeCsvField(null), "");
  assert.equal(escapeCsvField(undefined), "");
});

test("commas, quotes and line breaks force quoting", () => {
  assert.equal(escapeCsvField("a,b"), '"a,b"');
  assert.equal(escapeCsvField('say "hi"'), '"say ""hi"""');
  assert.equal(escapeCsvField("line1\nline2"), '"line1\nline2"');
  assert.equal(escapeCsvField("line1\r\nline2"), '"line1\r\nline2"');
  assert.equal(escapeCsvField("cr\rcr"), '"cr\rcr"');
});

test("empty string stays empty and leading spaces are kept", () => {
  assert.equal(escapeCsvField(""), "");
  assert.equal(escapeCsvField(" x"), " x");
});

test("records use CRLF, end with one, and follow the column order", () => {
  const csv = toCsv(["id", "comment"], [
    { id: "A", comment: 'He said "no", twice' },
    { id: "B", comment: null },
  ]);
  assert.equal(csv, 'id,comment\r\nA,"He said ""no"", twice"\r\nB,\r\n');
});

test("no rows still yields a header line", () => {
  assert.equal(toCsv(["a", "b"], []), "a,b\r\n");
});
