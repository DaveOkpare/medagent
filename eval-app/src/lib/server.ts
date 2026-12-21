/**
 * Server entry to storage: the gateway, with the corpus imported on first use
 * when running on the default SQLite backend (a hosted Supabase project is
 * filled deliberately, with `npm run import` or the admin Import button).
 */
import path from "node:path";
import { hasCorpus, importCorpus, DEFAULT_CORPUS_DIR } from "./import-service.ts";
import type { Gateway } from "./store/gateway.ts";
import { getGateway } from "./store/index.ts";

const holder = globalThis as unknown as { __medagentReady?: Promise<Gateway> };

export function corpusDir(): string {
  return path.resolve(process.env.CORPUS_DIR || DEFAULT_CORPUS_DIR);
}

async function prepare(): Promise<Gateway> {
  const gateway = getGateway();
  if (gateway.backend === "sqlite" && !(await hasCorpus(gateway))) await importCorpus(gateway, corpusDir());
  return gateway;
}

export function getStore(): Promise<Gateway> {
  holder.__medagentReady ??= prepare().catch((error) => {
    holder.__medagentReady = undefined;
    throw error;
  });
  return holder.__medagentReady;
}
