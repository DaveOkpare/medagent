/**
 * The persistence seam. Every service in the app talks to this narrow
 * interface; `sqlite-gateway.ts` and `supabase-gateway.ts` implement it, and
 * `index.ts` picks one from the environment. Queries are equality filters
 * only (a list value means IN), which is all the app needs and what both
 * backends express natively.
 */
import type { Row } from "./rows.ts";
import type { TableName } from "./schema.ts";

export type Where<T extends TableName> = {
  [K in keyof Row<T>]?: Row<T>[K] | Row<T>[K][] | null;
};

export interface Query<T extends TableName> {
  orderBy?: [keyof Row<T> & string, "asc" | "desc"][];
  limit?: number;
  /** Restrict the columns read; skipped columns are absent from the rows. */
  columns?: (keyof Row<T> & string)[];
}

export class UniqueViolationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UniqueViolationError";
  }
}

export interface Gateway {
  readonly backend: "sqlite" | "supabase";
  select<T extends TableName>(table: T, where?: Where<T>, query?: Query<T>): Promise<Row<T>[]>;
  count<T extends TableName>(table: T, where?: Where<T>): Promise<number>;
  /** Throws `UniqueViolationError` when a key already exists. */
  insert<T extends TableName>(table: T, rows: Row<T> | Row<T>[]): Promise<void>;
  /** Insert, replacing the row with the same `conflict` columns. */
  upsert<T extends TableName>(table: T, rows: Row<T> | Row<T>[], conflict: string[]): Promise<void>;
  update<T extends TableName>(table: T, where: Where<T>, patch: Partial<Row<T>>): Promise<number>;
  remove<T extends TableName>(table: T, where: Where<T>): Promise<number>;
  /** Atomically increments the named counter and returns its new value. */
  nextSequence(name: string): Promise<number>;
}

export async function selectOne<T extends TableName>(
  gateway: Gateway,
  table: T,
  where: Where<T>,
): Promise<Row<T> | null> {
  const rows = await gateway.select(table, where, { limit: 1 });
  return rows[0] ?? null;
}
