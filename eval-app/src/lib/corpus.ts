/**
 * Reads the imported corpus: patients, encounters and conversation records,
 * each with the doctors' edits laid over the stored original.
 */
import { mergeAddedTurns } from "./added-turns.ts";
import { citationsOf, type Citation } from "./citations.ts";
import { applyEdits, fieldEdits, type FieldEdit } from "./edit-overlay.ts";
import { selectOne, type Gateway } from "./store/gateway.ts";
import type { ConversationRow, ConversationSummaryRow, PatientRow, RecordEditRow } from "./store/rows.ts";
import type { ConversationRecord, Encounter, PatientBundle } from "./types.ts";
import { redactForClinician } from "./turn-criteria.ts";

export { sessionKeyOf as sessionKey } from "./documents.ts";
export const encounterKey = (patientId: string, eventIndex: number | string): string => `${patientId}:${eventIndex}`;
export const turnKey = (key: string, index: number): string => `${key}#${index}`;
export const criterionKey = (key: string, criterionId: string): string => `${key}#${criterionId}`;
export const briefKey = (key: string, segmentId: string): string => `${key}#${segmentId}`;

const PATIENT_LIST_COLUMNS = ["patient_id", "cohort", "name", "age", "sex", "nationality", "tier"] as const;
const SUMMARY_COLUMNS = [
  "session_key",
  "patient_id",
  "session_id",
  "is_fixture",
  "turn_count",
  "segment_count",
  "themes",
  "imported_at",
] as const;

export type PatientListItem = Pick<PatientRow, (typeof PATIENT_LIST_COLUMNS)[number]> & {
  encounter_count: number;
  conversation_count: number;
};

export async function listConversationSummaries(gateway: Gateway, patientId?: string): Promise<ConversationSummaryRow[]> {
  const where = patientId ? { patient_id: patientId } : {};
  const rows = await gateway.select("conversations", where, { columns: [...SUMMARY_COLUMNS], orderBy: [["session_key", "asc"]] });
  return rows as ConversationSummaryRow[];
}

export async function listPatients(gateway: Gateway): Promise<PatientListItem[]> {
  const [patients, encounters, conversations] = await Promise.all([
    gateway.select("patients", {}, { columns: [...PATIENT_LIST_COLUMNS], orderBy: [["patient_id", "asc"]] }),
    gateway.select("encounters", {}, { columns: ["patient_id"] }),
    gateway.select("conversations", {}, { columns: ["patient_id"] }),
  ]);
  const tally = (rows: { patient_id: string }[]): Map<string, number> => {
    const counts = new Map<string, number>();
    for (const row of rows) counts.set(row.patient_id, (counts.get(row.patient_id) ?? 0) + 1);
    return counts;
  };
  const encounterCounts = tally(encounters);
  const conversationCounts = tally(conversations);
  return patients.map((patient) => ({
    ...patient,
    encounter_count: encounterCounts.get(patient.patient_id) ?? 0,
    conversation_count: conversationCounts.get(patient.patient_id) ?? 0,
  }));
}

export interface EditedEncounter {
  encounter: Encounter;
  edits: Record<string, FieldEdit>;
}

export async function listEncounterEdits(gateway: Gateway, patientId: string): Promise<Map<number, RecordEditRow[]>> {
  const all = await gateway.select(
    "record_edits",
    { scope: patientId, entity_type: "encounter" },
    { orderBy: [["created_at", "asc"]] },
  );
  const prefix = `${patientId}:`;
  const byEncounter = new Map<number, RecordEditRow[]>();
  for (const edit of all) {
    const index = Number(edit.entity_key.slice(prefix.length));
    byEncounter.set(index, [...(byEncounter.get(index) ?? []), edit]);
  }
  return byEncounter;
}

/** The patient with every encounter, edits applied; `edits` is keyed by event index. */
export async function getPatientBundle(
  gateway: Gateway,
  patientId: string,
): Promise<{ bundle: PatientBundle; edits: Map<number, Record<string, FieldEdit>> } | null> {
  const patient = await selectOne(gateway, "patients", { patient_id: patientId });
  if (!patient) return null;
  const rows = await gateway.select("encounters", { patient_id: patientId }, { orderBy: [["event_index", "asc"]] });
  const editsByEncounter = await listEncounterEdits(gateway, patientId);
  const edits = new Map<number, Record<string, FieldEdit>>();
  const encounters = rows.map((row) => {
    const list = editsByEncounter.get(row.event_index) ?? [];
    edits.set(row.event_index, fieldEdits(list));
    return applyEdits(row.data as unknown as Encounter, list);
  });
  return { bundle: { ...patient.data, encounters }, edits };
}

export interface ConversationView {
  record: ConversationRecord;
  summary: ConversationSummaryRow;
  turnEdits: Record<number, FieldEdit>;
  criterionEdits: Record<string, Record<string, FieldEdit>>;
  briefEdits: Record<string, FieldEdit>;
}

function groupBy<T>(rows: T[], key: (row: T) => string): Map<string, T[]> {
  const groups = new Map<string, T[]>();
  for (const row of rows) groups.set(key(row), [...(groups.get(key(row)) ?? []), row]);
  return groups;
}

function overlayRecord(record: ConversationRecord, key: string, edits: RecordEditRow[]) {
  const turnEdits: Record<number, FieldEdit> = {};
  const criterionEdits: Record<string, Record<string, FieldEdit>> = {};
  const briefEdits: Record<string, FieldEdit> = {};
  const byEntity = groupBy(edits, (edit) => `${edit.entity_type}|${edit.entity_key}`);
  const next: ConversationRecord = {
    ...record,
    turns: record.turns.map((turn) => {
      const list = byEntity.get(`turn|${turnKey(key, turn.index)}`) ?? [];
      if (list.length === 0) return turn;
      turnEdits[turn.index] = fieldEdits(list).content;
      return applyEdits(turn, list);
    }),
    segments: record.segments.map((segment) => {
      const briefList = byEntity.get(`brief|${briefKey(key, segment.segment_id)}`) ?? [];
      if (briefList.length) briefEdits[segment.segment_id] = fieldEdits(briefList).brief;
      const patchSide = (criteria: typeof segment.rubric.ai_agent) =>
        criteria.map((criterion) => {
          const list = byEntity.get(`criterion|${criterionKey(key, criterion.id)}`) ?? [];
          if (list.length === 0) return criterion;
          criterionEdits[criterion.id] = fieldEdits(list);
          return applyEdits(criterion, list);
        });
      return {
        ...applyEdits(segment, briefList),
        rubric: { ai_agent: patchSide(segment.rubric?.ai_agent ?? []), user_agent: patchSide(segment.rubric?.user_agent ?? []) },
      };
    }),
  };
  return { record: next, turnEdits, criterionEdits, briefEdits };
}

export async function getConversationRow(gateway: Gateway, key: string): Promise<ConversationRow | null> {
  return selectOne(gateway, "conversations", { session_key: key });
}

/**
 * One conversation as the viewer may see it: edits applied, and for anyone who
 * is not an engineer, without engineer-only criteria and tool-call arguments.
 */
export async function getConversation(
  gateway: Gateway,
  key: string,
  isEngineer: boolean,
): Promise<ConversationView | null> {
  const row = await getConversationRow(gateway, key);
  if (!row) return null;
  const [edits, added] = await Promise.all([
    gateway.select("record_edits", { scope: key }, { orderBy: [["created_at", "asc"]] }),
    gateway.select("added_turns", { session_key: key }, { orderBy: [["seq", "asc"]] }),
  ]);
  const overlaid = overlayRecord(row.record, key, edits);
  const merged = { ...overlaid.record, turns: mergeAddedTurns(overlaid.record.turns, added) };
  const { record: _record, ...summary } = row;
  return { ...overlaid, record: isEngineer ? merged : redactForClinician(merged), summary };
}

/** Every citation the patient's imported conversations make; empty when none are imported. */
export async function patientCitations(gateway: Gateway, patientId: string): Promise<Citation[]> {
  const rows = await gateway.select("conversations", { patient_id: patientId });
  return rows.flatMap((row) => citationsOf(row.record));
}
