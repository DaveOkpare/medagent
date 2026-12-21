/**
 * Loads the exported corpus (`eval-app/corpus/patients/*.json` bundles and
 * `eval-app/corpus/records/*.json` conversation records, see
 * `docs/validation_platform.md`) into whichever backend is active. Importing
 * again replaces the stored originals; doctors' edits, ratings and
 * assignments live in other tables and are untouched.
 */
import { readdirSync, readFileSync, existsSync } from "node:fs";
import path from "node:path";
import { sessionKey } from "./corpus.ts";
import type { Gateway } from "./store/gateway.ts";
import type { ConversationRow, EncounterRow, PatientRow } from "./store/rows.ts";
import type { ConversationRecord, PatientBundle } from "./types.ts";

export const DEFAULT_CORPUS_DIR = "./corpus";
const SUPPORTED_SCHEMA_VERSION = 1;
const FIXTURE_RUN_ID = "FIXTURE";

export interface ImportSummary {
  patients: number;
  encounters: number;
  conversations: number;
  skipped: string[];
}

function readJson(file: string): unknown {
  return JSON.parse(readFileSync(file, "utf-8")) as unknown;
}

function jsonFiles(dir: string): string[] {
  return existsSync(dir) ? readdirSync(dir).filter((name) => name.endsWith(".json")).sort().map((n) => path.join(dir, n)) : [];
}

function asBundle(value: unknown, file: string): PatientBundle {
  const bundle = value as Partial<PatientBundle>;
  if (bundle.schema_version !== SUPPORTED_SCHEMA_VERSION || !bundle.patient_id || !bundle.patient) {
    const msg = `${file} is not a patient bundle (schema_version ${SUPPORTED_SCHEMA_VERSION} expected).`;
    throw new Error(msg);
  }
  return bundle as PatientBundle;
}

export function patientRows(bundle: PatientBundle, importedAt: string): { patient: PatientRow; encounters: EncounterRow[] } {
  const { encounters, ...rest } = bundle;
  const age = Number.parseInt(String(bundle.patient.age), 10);
  return {
    patient: {
      patient_id: bundle.patient_id,
      cohort: bundle.cohort ?? "main",
      name: bundle.patient.name,
      age: Number.isNaN(age) ? null : age,
      sex: bundle.patient.sex ?? null,
      nationality: bundle.patient.nationality ?? null,
      tier: bundle.patient.tier ?? null,
      data: rest,
      imported_at: importedAt,
    },
    encounters: encounters.map((encounter) => ({
      patient_id: bundle.patient_id,
      event_index: encounter.event_index,
      offset_days: encounter.offset_days,
      setting: encounter.metadata?.setting ?? null,
      severity: encounter.metadata?.severity ?? null,
      linked_condition: encounter.metadata?.linked_condition ?? null,
      data: encounter as unknown as Record<string, unknown>,
    })),
  };
}

export function conversationRow(record: ConversationRecord, importedAt: string): ConversationRow {
  const themes = [...new Set(record.segments.map((s) => s.discussion_type).filter((t): t is string => Boolean(t)))];
  return {
    session_key: sessionKey(record.patient_id, record.session_id),
    patient_id: record.patient_id,
    session_id: record.session_id,
    is_fixture: record.run?.run_id === FIXTURE_RUN_ID,
    turn_count: record.turns.length,
    segment_count: record.segments.length,
    themes,
    record,
    imported_at: importedAt,
  };
}

function asRecord(value: unknown, file: string): ConversationRecord {
  const record = value as Partial<ConversationRecord>;
  if (record.schema_version !== SUPPORTED_SCHEMA_VERSION || !record.patient_id || !record.session_id || !Array.isArray(record.turns)) {
    const msg = `${file} is not a conversation record (schema_version ${SUPPORTED_SCHEMA_VERSION} expected).`;
    throw new Error(msg);
  }
  return record as ConversationRecord;
}

export async function importCorpus(gateway: Gateway, corpusDir: string = DEFAULT_CORPUS_DIR): Promise<ImportSummary> {
  const summary: ImportSummary = { patients: 0, encounters: 0, conversations: 0, skipped: [] };
  const importedAt = new Date().toISOString();
  for (const file of jsonFiles(path.join(corpusDir, "patients"))) {
    const { patient, encounters } = patientRows(asBundle(readJson(file), file), importedAt);
    await gateway.remove("encounters", { patient_id: patient.patient_id });
    await gateway.upsert("patients", patient, ["patient_id"]);
    await gateway.insert("encounters", encounters);
    summary.patients += 1;
    summary.encounters += encounters.length;
  }
  for (const file of jsonFiles(path.join(corpusDir, "records"))) {
    const row = conversationRow(asRecord(readJson(file), file), importedAt);
    if ((await gateway.count("patients", { patient_id: row.patient_id })) === 0) {
      summary.skipped.push(`${path.basename(file)}: patient ${row.patient_id} is not imported`);
      continue;
    }
    await gateway.upsert("conversations", row, ["session_key"]);
    summary.conversations += 1;
  }
  return summary;
}

/** True once any patient has been imported. */
export async function hasCorpus(gateway: Gateway): Promise<boolean> {
  return (await gateway.count("patients")) > 0;
}
