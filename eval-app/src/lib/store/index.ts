/**
 * Picks the storage backend from the environment, once per process.
 * Supabase when NEXT_PUBLIC_SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are
 * both set, SQLite otherwise.
 */
import { SqliteAuthProvider, SupabaseAuthProvider, type AuthProvider } from "./auth-provider.ts";
import type { Gateway } from "./gateway.ts";
import { openSqliteGateway } from "./sqlite-gateway.ts";
import { openSupabaseGateway, type SupabaseSettings } from "./supabase-gateway.ts";

export function supabaseSettingsFromEnv(env: NodeJS.ProcessEnv = process.env): SupabaseSettings | null {
  const url = env.NEXT_PUBLIC_SUPABASE_URL?.trim();
  const serviceRoleKey = env.SUPABASE_SERVICE_ROLE_KEY?.trim();
  return url && serviceRoleKey ? { url, serviceRoleKey } : null;
}

export function backendName(env: NodeJS.ProcessEnv = process.env): "supabase" | "sqlite" {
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
      ? new SupabaseAuthProvider(gateway, { ...settings, anonKey: process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim() || null })
      : new SqliteAuthProvider(gateway);
  }
  return authHolder.__medagentAuth;
}

export function resetAuthProviderForTesting(): void {
  authHolder.__medagentAuth = undefined;
}
