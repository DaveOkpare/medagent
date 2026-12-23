/**
 * Picks the storage backend from the environment, once per process.
 * Supabase when the project URL and a server key are both set, SQLite otherwise.
 * Supabase renamed its keys: the secret key (SUPABASE_SECRET_KEY) replaces the
 * legacy service role key, the publishable key replaces the anon key. Either
 * spelling is read.
 */
import { SqliteAuthProvider, SupabaseAuthProvider, type AuthProvider } from "./auth-provider.ts";
import type { Gateway } from "./gateway.ts";
import { openSqliteGateway } from "./sqlite-gateway.ts";
import { openSupabaseGateway, type SupabaseSettings } from "./supabase-gateway.ts";

type EnvVars = Record<string, string | undefined>;

function firstSet(env: EnvVars, names: string[]): string | null {
  for (const name of names) {
    const value = env[name]?.trim();
    if (value) return value;
  }
  return null;
}

export function supabaseSettingsFromEnv(env: EnvVars = process.env): SupabaseSettings | null {
  const url = firstSet(env, ["NEXT_PUBLIC_SUPABASE_URL"]);
  const serviceRoleKey = firstSet(env, ["SUPABASE_SECRET_KEY", "SUPABASE_SERVICE_ROLE_KEY"]);
  return url && serviceRoleKey ? { url, serviceRoleKey } : null;
}

export function supabaseBrowserKeyFromEnv(env: EnvVars = process.env): string | null {
  return firstSet(env, ["NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "NEXT_PUBLIC_SUPABASE_ANON_KEY"]);
}

export function backendName(env: EnvVars = process.env): "supabase" | "sqlite" {
  return supabaseSettingsFromEnv(env) ? "supabase" : "sqlite";
}

const holder = globalThis as unknown as { __medagentGateway?: Gateway };

/** Pinned to globalThis: Next dev compiles every route as its own entry. */
export function getGateway(): Gateway {
  if (!holder.__medagentGateway) {
    const settings = supabaseSettingsFromEnv();
    holder.__medagentGateway = settings ? openSupabaseGateway(settings) : openSqliteGateway();
  }
  return holder.__medagentGateway;
}

/** Replaces the process-wide gateway; tests use it to run on an in-memory database. */
export function setGatewayForTesting(gateway: Gateway | undefined): void {
  holder.__medagentGateway = gateway;
}

const authHolder = globalThis as unknown as { __medagentAuth?: AuthProvider };

/** Accounts: Supabase Auth on the Supabase backend, bcrypt-hashed passwords on SQLite. */
export function getAuthProvider(): AuthProvider {
  if (!authHolder.__medagentAuth) {
    const settings = supabaseSettingsFromEnv();
    const gateway = getGateway();
    authHolder.__medagentAuth = settings
      ? new SupabaseAuthProvider(gateway, { ...settings, anonKey: supabaseBrowserKeyFromEnv() })
      : new SqliteAuthProvider(gateway);
  }
  return authHolder.__medagentAuth;
}

export function resetAuthProviderForTesting(): void {
  authHolder.__medagentAuth = undefined;
}
