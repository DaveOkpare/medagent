/**
 * Supabase (Postgres) implementation of the gateway. Used when
 * NEXT_PUBLIC_SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are set. The server
 * talks to Postgres with the service-role key (so it bypasses row-level
 * security; authorisation is done by the app's own role checks), while the
 * policies in `supabase/migrations` protect the tables from anyone holding
 * only the public anon key.
 */
import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { UniqueViolationError, type Gateway, type Query, type Where } from "./gateway.ts";
import type { Row } from "./rows.ts";
import type { TableName } from "./schema.ts";

const PAGE_SIZE = 1000;
const POSTGRES_UNIQUE_VIOLATION = "23505";

interface Filterable<Self> {
  eq(column: string, value: unknown): Self;
  in(column: string, values: unknown[]): Self;
  is(column: string, value: null): Self;
}

/** The few builder methods used to page a select; the library's own generic type is too deep to follow with a dynamic table name. */
interface SelectQuery extends Filterable<SelectQuery> {
  order(column: string, options: { ascending: boolean }): SelectQuery;
  range(from: number, to: number): PromiseLike<{ data: unknown[] | null; error: { message: string; code?: string } | null }>;
}

interface CountQuery extends Filterable<CountQuery>, PromiseLike<{ count: number | null; error: { message: string; code?: string } | null }> {}

function applyWhere<Q extends Filterable<Q>>(query: Q, where: Record<string, unknown> | undefined): Q {
  let out = query;
  for (const [name, value] of Object.entries(where ?? {})) {
    if (value === undefined) continue;
    if (value === null) out = out.is(name, null);
    else if (Array.isArray(value)) out = out.in(name, value);
    else out = out.eq(name, value);
  }
  return out;
}

function fail(action: string, error: { message: string; code?: string }): never {
  if (error.code === POSTGRES_UNIQUE_VIOLATION) throw new UniqueViolationError(error.message);
  const msg = `Supabase ${action} failed: ${error.message}`;
  throw new Error(msg);
}

class SupabaseGateway implements Gateway {
  readonly backend = "supabase" as const;
  private readonly client: SupabaseClient;

  constructor(client: SupabaseClient) {
    this.client = client;
  }

  async select<T extends TableName>(table: T, where?: Where<T>, query: Query<T> = {}): Promise<Row<T>[]> {
    const columns = query.columns?.length ? query.columns.join(",") : "*";
    const wanted = query.limit ?? Number.POSITIVE_INFINITY;
    const rows: Row<T>[] = [];
    while (rows.length < wanted) {
      const from = rows.length;
      const to = Math.min(from + PAGE_SIZE, wanted) - 1;
      const base = this.client.from(table as string).select(columns as "*") as unknown as SelectQuery;
      let request = applyWhere(base, where as Record<string, unknown>);
      for (const [column, direction] of query.orderBy ?? []) {
        request = request.order(column, { ascending: direction === "asc" });
      }
      const { data, error } = await request.range(from, to);
      if (error) fail(`select on ${table}`, error);
      const page = (data ?? []) as unknown as Row<T>[];
      rows.push(...page);
      if (page.length < to - from + 1) break;
    }
    return rows;
  }

  async count<T extends TableName>(table: T, where?: Where<T>): Promise<number> {
    const base = this.client.from(table as string).select("*", { count: "exact", head: true }) as unknown as CountQuery;
    const request = applyWhere(base, where as Record<string, unknown>);
    const { count, error } = await request;
    if (error) fail(`count on ${table}`, error);
    return count ?? 0;
  }

  async insert<T extends TableName>(table: T, rows: Row<T> | Row<T>[]): Promise<void> {
    const list = Array.isArray(rows) ? rows : [rows];
    for (let start = 0; start < list.length; start += PAGE_SIZE) {
      const { error } = await this.client.from(table).insert(list.slice(start, start + PAGE_SIZE));
      if (error) fail(`insert into ${table}`, error);
    }
  }

  async upsert<T extends TableName>(table: T, rows: Row<T> | Row<T>[], conflict: string[]): Promise<void> {
    const list = Array.isArray(rows) ? rows : [rows];
    for (let start = 0; start < list.length; start += PAGE_SIZE) {
      const batch = list.slice(start, start + PAGE_SIZE);
      const { error } = await this.client.from(table).upsert(batch, { onConflict: conflict.join(",") });
      if (error) fail(`upsert into ${table}`, error);
    }
  }

  async update<T extends TableName>(table: T, where: Where<T>, patch: Partial<Row<T>>): Promise<number> {
    const request = applyWhere(this.client.from(table as string).update(patch as Record<string, unknown>), where as Record<string, unknown>);
    const { data, error } = await request.select();
    if (error) fail(`update on ${table}`, error);
    return data?.length ?? 0;
  }

  async remove<T extends TableName>(table: T, where: Where<T>): Promise<number> {
    const request = applyWhere(this.client.from(table).delete(), where as Record<string, unknown>);
    const { data, error } = await request.select();
    if (error) fail(`delete on ${table}`, error);
    return data?.length ?? 0;
  }

  async nextSequence(name: string): Promise<number> {
    const { data, error } = await this.client.rpc("next_sequence", { sequence_name: name });
    if (error) fail("next_sequence", error);
    return data as number;
  }
}

export interface SupabaseSettings {
  url: string;
  serviceRoleKey: string;
}

export function createSupabaseClient({ url, serviceRoleKey }: SupabaseSettings): SupabaseClient {
  return createClient(url, serviceRoleKey, { auth: { persistSession: false, autoRefreshToken: false } });
}

export function openSupabaseGateway(settings: SupabaseSettings): Gateway {
  return new SupabaseGateway(createSupabaseClient(settings));
}
