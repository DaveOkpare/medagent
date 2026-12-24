import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { TABLES, type ColumnType } from "../src/lib/store/schema.ts";

const MIGRATIONS = path.resolve(import.meta.dirname, "../../supabase/migrations");
const SQL_TYPE: Record<ColumnType, string> = { text: "text", int: "integer", real: "double precision", bool: "boolean", json: "jsonb" };
const SQLITE_ONLY_TABLES = ["credentials"];

const sql = readdirSync(MIGRATIONS).filter((f) => f.endsWith(".sql")).sort().map((f) => readFileSync(path.join(MIGRATIONS, f), "utf-8")).join("\n");

function columnsOf(table: string): Record<string, string> {
  const match = new RegExp(`create table public\\.${table} \\(\\n([\\s\\S]*?)\\n\\);`).exec(sql);
  assert.ok(match, `table ${table} is declared`);
  const columns: Record<string, string> = {};
  for (const line of match[1].split("\n")) {
    const parts = /^\s+(\w+) (text|integer|double precision|boolean|jsonb)\b/.exec(line);
    if (parts) columns[parts[1]] = parts[2];
  }
  const added = sql.matchAll(new RegExp(`alter table public\\.${table} add column (\\w+) (text|integer|double precision|boolean|jsonb)\\b`, "g"));
  for (const [, column, type] of added) columns[column] = type;
  return columns;
}

const shared = Object.entries(TABLES).filter(([name]) => !SQLITE_ONLY_TABLES.includes(name));

for (const [name, spec] of shared) {
  test(`the migration declares ${name} with the same columns and types`, () => {
    const expected = Object.fromEntries(Object.entries(spec.columns).map(([c, t]) => [c, SQL_TYPE[t as ColumnType]]));
    assert.deepEqual(columnsOf(name), expected);
  });

  test(`row level security is on for ${name}`, () => {
    assert.match(sql, new RegExp(`alter table public\\.${name} enable row level security;`));
  });
}

test("the migration declares no table the app does not know", () => {
  const declared = [...sql.matchAll(/create table public\.(\w+)/g)].map((m) => m[1]).sort();
  assert.deepEqual(declared, shared.map(([name]) => name).sort());
});

test("the next_sequence function is callable only by the service role", () => {
  assert.match(sql, /grant execute on function public\.next_sequence\(text\) to service_role/);
});

test("conversations has no read policy for browsers", () => {
  assert.doesNotMatch(sql, /create policy [^;]* on public\.conversations/);
});
