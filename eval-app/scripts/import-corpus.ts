/**
 * Loads the exported corpus (`corpus/`, written by `python -m review_export`)
 * into the active backend: Supabase when its environment variables are set,
 * SQLite otherwise. Safe to repeat; records are upserted.
 */
import { importCorpus } from "../src/lib/import-service.ts";
import { backendName, getGateway } from "../src/lib/store/index.ts";

const directory = process.env.CORPUS_DIR || "./corpus";
const summary = await importCorpus(getGateway(), directory);
console.log(`Backend: ${backendName()}`);
console.log(`Imported ${summary.patients} patients, ${summary.encounters} encounters, ${summary.conversations} conversations from ${directory}.`);
for (const note of summary.skipped) console.log(`Skipped: ${note}`);
