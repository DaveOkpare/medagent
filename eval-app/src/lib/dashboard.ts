/** Numbers for the home page: what is left to validate, for this doctor and overall. */
import { listQueue, type QueueItem } from "./assignment-service.ts";
import { listConversationSummaries } from "./corpus.ts";
import type { Gateway } from "./store/gateway.ts";
import type { RecordEditRow } from "./store/rows.ts";
import { validationProgress } from "./validation-service.ts";
import type { Doctor } from "./types.ts";

export interface Dashboard {
  patients: number;
  encounters: number;
  validatedEncounters: number;
  flaggedEncounters: number;
  conversations: number;
  queue: QueueItem[];
  myEdits: RecordEditRow[];
  myValidations: number;
  nextEncounter: { patientId: string; patientName: string; eventIndex: number } | null;
  backend: Gateway["backend"];
}

export async function loadDashboard(gateway: Gateway, doctor: Doctor): Promise<Dashboard> {
  const [patients, progress, conversations, queue, myEdits, mine, encounterRows] = await Promise.all([
    gateway.select("patients", {}, { columns: ["patient_id", "name"], orderBy: [["patient_id", "asc"]] }),
    validationProgress(gateway),
    listConversationSummaries(gateway),
    listQueue(gateway, doctor),
    gateway.select("record_edits", { user_id: doctor.id }, { orderBy: [["created_at", "desc"]], limit: 6 }),
    gateway.select("validations", { user_id: doctor.id, entity_type: "encounter" }),
    gateway.select("encounters", {}, { columns: ["patient_id", "event_index"], orderBy: [["patient_id", "asc"], ["event_index", "asc"]] }),
  ]);
  const total = [...progress.values()];
  const done = new Set(mine.map((row) => row.entity_key));
  const next = encounterRows.find((row) => !done.has(`${row.patient_id}:${row.event_index}`));
  return {
    patients: patients.length,
    encounters: total.reduce((n, p) => n + p.encounters, 0),
    validatedEncounters: total.reduce((n, p) => n + p.validated, 0),
    flaggedEncounters: total.reduce((n, p) => n + p.withIssues, 0),
    conversations: conversations.length,
    queue,
    myEdits,
    myValidations: mine.length,
    nextEncounter: next
      ? { patientId: next.patient_id, patientName: patients.find((p) => p.patient_id === next.patient_id)?.name ?? next.patient_id, eventIndex: next.event_index }
      : null,
    backend: gateway.backend,
  };
}
