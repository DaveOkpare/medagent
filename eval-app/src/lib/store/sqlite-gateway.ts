/**
 * SQLite implementation of the gateway: one file at EVAL_DB_PATH, created and
 * migrated on first use from the table descriptions in schema.ts. The default
 * backend, so the app runs and its tests pass without any credentials.
 */
import { mkdirSync } from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { UniqueViolationError, type Gateway, type Query, type Where } from "./gateway.ts";
import type { Row } from "./rows.ts";
import { TABLES, TABLE_NAMES, type ColumnType, type TableName, type TableSpec } from "./schema.ts";

const DEFAULT_DB_PATH = "./data/validation.db";
const BUSY_TIMEOUT_MS = 5000;
const SQL_TYPE: Record<ColumnType, string> = {
  text: "TEXT",
  int: "INTEGER",
  real: "REAL",
  bool: "INTEGER",
  json: "TEXT",
};

type Sql = Database.Database;
type Cell = string | number | null;

function spec(table: TableName): TableSpec {
  return TABLES[table] as TableSpec;
}

function createTableSql(table: TableName): string {
  const { columns, primaryKey, nullable = [], unique = [] } = spec(table);
  const lines = Object.entries(columns).map(([name, type]) => {
    const notNull = nullable.includes(name) ? "" : " NOT NULL";
    return `${name} ${SQL_TYPE[type]}${notNull}`;
  });
  lines.push(`PRIMARY KEY (${primaryKey.join(", ")})`);
  for (const column of unique) lines.push(`UNIQUE (${column})`);
  return `CREATE TABLE IF NOT EXISTS ${table} (\n  ${lines.join(",\n  ")}\n);`;
}

function createIndexSql(table: TableName): string[] {
  return (spec(table).indexes ?? []).map(
    (columns) => `CREATE INDEX IF NOT EXISTS idx_${table}_${columns.join("_")} ON ${table}(${columns.join(", ")});`,
  );
}

/** Adds the columns an older database file lacks, filled with their documented defaults. */
function addMissingColumns(db: Sql): void {
  for (const table of TABLE_NAMES) {
    const { columns, defaults = {} } = spec(table);
    const present = new Set((db.prepare(`PRAGMA table_info(${table})`).all() as { name: string }[]).map((c) => c.name));
    for (const [name, type] of Object.entries(columns)) {
      if (present.has(name)) continue;
      const fallback = defaults[name];
      if (fallback === undefined) {
        const msg = `Column ${table}.${name} is missing and has no default to add it with.`;
        throw new Error(msg);
      }
      db.exec(`ALTER TABLE ${table} ADD COLUMN ${name} ${SQL_TYPE[type]} NOT NULL DEFAULT '${fallback}'`);
    }
  }
}

export function sqliteSchemaSql(): string {
  return TABLE_NAMES.flatMap((table) => [createTableSql(table), ...createIndexSql(table)]).join("\n");
}

function toCell(type: ColumnType, value: unknown): Cell {
  if (value === null || value === undefined) return null;
  if (type === "json") return JSON.stringify(value);
  if (type === "bool") return value ? 1 : 0;
  return value as Cell;
}

function fromCell(type: ColumnType, value: Cell): unknown {
  if (value === null) return null;
  if (type === "json") return JSON.parse(value as string);
  if (type === "bool") return value === 1;
  return value;
}

function decodeRow<T extends TableName>(table: T, raw: Record<string, Cell>): Row<T> {
  const { columns } = spec(table);
  const out: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(raw)) out[name] = fromCell(columns[name], value);
  return out as unknown as Row<T>;
}

function encodeParams(table: TableName, values: Record<string, unknown>): Record<string, Cell> {
  const { columns } = spec(table);
  const out: Record<string, Cell> = {};
  for (const [name, value] of Object.entries(values)) out[name] = toCell(columns[name], value);
  return out;
}

interface Clause {
  sql: string;
  params: Cell[];
}

function whereClause(table: TableName, where: Record<string, unknown> | undefined): Clause {
  const parts: string[] = [];
  const params: Cell[] = [];
  const { columns } = spec(table);
  for (const [name, value] of Object.entries(where ?? {})) {
    if (value === undefined) continue;
    if (value === null) parts.push(`${name} IS NULL`);
    else if (Array.isArray(value)) {
      if (value.length === 0) parts.push("1 = 0");
      else {
        parts.push(`${name} IN (${value.map(() => "?").join(", ")})`);
        params.push(...value.map((v) => toCell(columns[name], v)));
      }
    } else {
      parts.push(`${name} = ?`);
      params.push(toCell(columns[name], value));
    }
  }
  return { sql: parts.length ? ` WHERE ${parts.join(" AND ")}` : "", params };
}

function isUniqueViolation(error: unknown): boolean {
  const code = (error as { code?: string }).code ?? "";
  return code.startsWith("SQLITE_CONSTRAINT_UNIQUE") || code.startsWith("SQLITE_CONSTRAINT_PRIMARYKEY");
}

class SqliteGateway implements Gateway {
  readonly backend = "sqlite" as const;
  private readonly db: Sql;

  constructor(db: Sql) {
    this.db = db;
  }

  async select<T extends TableName>(table: T, where?: Where<T>, query: Query<T> = {}): Promise<Row<T>[]> {
    const clause = whereClause(table, where);
    const columns = query.columns?.length ? query.columns.join(", ") : "*";
    const order = query.orderBy?.length ? ` ORDER BY ${query.orderBy.map(([c, d]) => `${c} ${d}`).join(", ")}` : "";
    const limit = query.limit ? ` LIMIT ${Math.floor(query.limit)}` : "";
    const rows = this.db.prepare(`SELECT ${columns} FROM ${table}${clause.sql}${order}${limit}`).all(...clause.params);
    return (rows as Record<string, Cell>[]).map((row) => decodeRow(table, row));
  }

  async count<T extends TableName>(table: T, where?: Where<T>): Promise<number> {
    const clause = whereClause(table, where);
    const row = this.db.prepare(`SELECT COUNT(*) AS n FROM ${table}${clause.sql}`).get(...clause.params) as { n: number };
    return row.n;
  }

  private write(table: TableName, rows: object | object[], verb: string, tail: string): void {
    const list = Array.isArray(rows) ? rows : [rows];
    if (list.length === 0) return;
    const names = Object.keys(list[0]);
    const sql = `${verb} INTO ${table} (${names.join(", ")}) VALUES (${names.map((n) => `@${n}`).join(", ")})${tail}`;
    const statement = this.db.prepare(sql);
    try {
      this.db.transaction(() => {
        for (const row of list) statement.run(encodeParams(table, row as Record<string, unknown>));
      })();
    } catch (error) {
      if (isUniqueViolation(error)) throw new UniqueViolationError((error as Error).message);
      throw error;
    }
  }

  async insert<T extends TableName>(table: T, rows: Row<T> | Row<T>[]): Promise<void> {
    this.write(table, rows, "INSERT", "");
  }

  async upsert<T extends TableName>(table: T, rows: Row<T> | Row<T>[], conflict: string[]): Promise<void> {
    const list = Array.isArray(rows) ? rows : [rows];
    if (list.length === 0) return;
    const updates = Object.keys(list[0])
      .filter((name) => !conflict.includes(name))
      .map((name) => `${name} = excluded.${name}`);
    const action = updates.length ? `DO UPDATE SET ${updates.join(", ")}` : "DO NOTHING";
    this.write(table, list, "INSERT", ` ON CONFLICT (${conflict.join(", ")}) ${action}`);
  }

  async update<T extends TableName>(table: T, where: Where<T>, patch: Partial<Row<T>>): Promise<number> {
    const clause = whereClause(table, where);
    const encoded = encodeParams(table, patch as Record<string, unknown>);
    const names = Object.keys(encoded);
    if (names.length === 0) return 0;
    const sql = `UPDATE ${table} SET ${names.map((n) => `${n} = ?`).join(", ")}${clause.sql}`;
    return this.db.prepare(sql).run(...names.map((n) => encoded[n]), ...clause.params).changes;
  }

  async remove<T extends TableName>(table: T, where: Where<T>): Promise<number> {
    const clause = whereClause(table, where);
    return this.db.prepare(`DELETE FROM ${table}${clause.sql}`).run(...clause.params).changes;
  }

  async nextSequence(name: string): Promise<number> {
    const bump = this.db.transaction((): number => {
      this.db
        .prepare("INSERT INTO counters (name, value) VALUES (?, 1) ON CONFLICT (name) DO UPDATE SET value = value + 1")
        .run(name);
      return (this.db.prepare("SELECT value FROM counters WHERE name = ?").get(name) as { value: number }).value;
    });
    return bump();
  }
}

/** Opens (creating and migrating) the database at `file`; ":memory:" for tests. */
export function openSqliteGateway(file: string = process.env.EVAL_DB_PATH || DEFAULT_DB_PATH): Gateway {
  if (file !== ":memory:") {
    const resolved = path.resolve(file);
    mkdirSync(path.dirname(resolved), { recursive: true });
    file = resolved;
  }
  const db = new Database(file);
  db.pragma("journal_mode = WAL");
  db.pragma(`busy_timeout = ${BUSY_TIMEOUT_MS}`);
  db.exec(sqliteSchemaSql());
  addMissingColumns(db);
  return new SqliteGateway(db);
}
