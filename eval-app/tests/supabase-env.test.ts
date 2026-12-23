import assert from "node:assert/strict";
import { test } from "node:test";
import { backendName, supabaseBrowserKeyFromEnv, supabaseSettingsFromEnv } from "../src/lib/store/index.ts";

const URL = "https://example.supabase.co";

test("no Supabase variables means SQLite", () => {
  assert.equal(backendName({}), "sqlite");
});

test("the url alone is not enough to switch to Supabase", () => {
  assert.equal(supabaseSettingsFromEnv({ NEXT_PUBLIC_SUPABASE_URL: URL }), null);
});

test("the new secret key name selects Supabase", () => {
  const settings = supabaseSettingsFromEnv({ NEXT_PUBLIC_SUPABASE_URL: URL, SUPABASE_SECRET_KEY: " sb_secret_x " });
  assert.deepEqual(settings, { url: URL, serviceRoleKey: "sb_secret_x" });
});

test("the legacy service role key name still selects Supabase", () => {
  assert.equal(backendName({ NEXT_PUBLIC_SUPABASE_URL: URL, SUPABASE_SERVICE_ROLE_KEY: "k" }), "supabase");
});

test("the secret key wins over a legacy key when both are set", () => {
  const settings = supabaseSettingsFromEnv({ NEXT_PUBLIC_SUPABASE_URL: URL, SUPABASE_SECRET_KEY: "new", SUPABASE_SERVICE_ROLE_KEY: "old" });
  assert.equal(settings?.serviceRoleKey, "new");
});

test("a blank value counts as unset", () => {
  assert.equal(supabaseSettingsFromEnv({ NEXT_PUBLIC_SUPABASE_URL: URL, SUPABASE_SECRET_KEY: "  ", SUPABASE_SERVICE_ROLE_KEY: "old" })?.serviceRoleKey, "old");
});

test("the browser key reads the publishable name, then the anon name", () => {
  assert.equal(supabaseBrowserKeyFromEnv({ NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY: "pub", NEXT_PUBLIC_SUPABASE_ANON_KEY: "anon" }), "pub");
  assert.equal(supabaseBrowserKeyFromEnv({ NEXT_PUBLIC_SUPABASE_ANON_KEY: "anon" }), "anon");
  assert.equal(supabaseBrowserKeyFromEnv({}), null);
});
