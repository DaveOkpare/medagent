/**
 * A doctor's verdict on an EMR record: valid, or has an issue (with a note).
 * Records are the encounter itself and each lab panel, imaging study and
 * prescription inside it. Several doctors may each give their own verdict.
 */
import { ReviewError } from "./review-error.ts";
import type { Gateway } from "./store/gateway.ts";
import type { ValidationEntityType, ValidationRow, ValidationStatus } from "./store/rows.ts";
import type { Doctor } from "./types.ts";

export const VALIDATION_TYPES: readonly ValidationEntityType[] = ["encounter", "lab", "imaging", "medication"];
const MAX_COMMENT_LENGTH = 500;

/** `PT000004:3` for an encounter, `PT000004:3:lab:1` for a record inside it. */
export function recordKey(patientId: string, eventIndex: number, kind: ValidationEntityType, position?: number): string {
  return kind === "encounter" ? `${patientId}:${eventIndex}` : `${patientId}:${eventIndex}:${kind}:${position ?? 0}`;
}

export interface ValidationInput {
  entityType: ValidationEntityType;
  entityKey: string;
  /** null removes the doctor's verdict. */
  status: ValidationStatus | null;
  comment: string;
}

export async function setValidation(gateway: Gateway, doctor: Doctor, input: ValidationInput): Promise<void> {
  if (!VALIDATION_TYPES.includes(input.entityType)) throw new ReviewError(400, "Unknown record type.");
  const scope = input.entityKey.split(":")[0];
  if ((await gateway.count("patients", { patient_id: scope })) === 0) throw new ReviewError(404, "Unknown patient.");
  const where = { entity_type: input.entityType, entity_key: input.entityKey, user_id: doctor.id };
  if (input.status === null) {
    await gateway.remove("validations", where);
    return;
  }
  const comment = input.comment.trim();
  if (input.status === "issue" && comment === "") throw new ReviewError(400, "Describe the issue so someone can fix it.");
  if (comment.length > MAX_COMMENT_LENGTH) throw new ReviewError(400, `Keep the note under ${MAX_COMMENT_LENGTH} characters.`);
  const row: ValidationRow = {
    scope,
    entity_type: input.entityType,
    entity_key: input.entityKey,
    user_id: doctor.id,
    rater_id: doctor.raterId,
    status: input.status,
    comment,
    updated_at: new Date().toISOString(),
  };
  await gateway.upsert("validations", row, ["entity_type", "entity_key", "user_id"]);
}

export interface RecordValidation {
  valid: number;
  issue: number;
  mine: ValidationStatus | null;
  myComment: string;
  issues: { raterId: string; comment: string }[];
}

export type ValidationMap = Record<string, RecordValidation>;

/** Verdicts on every record of one patient, keyed `"<entity_type>|<entity_key>"`. */
export async function validationsForPatient(gateway: Gateway, patientId: string, viewerId: string): Promise<ValidationMap> {
  const rows = await gateway.select("validations", { scope: patientId });
  const map: ValidationMap = {};
  for (const row of rows) {
    const key = `${row.entity_type}|${row.entity_key}`;
    const entry = (map[key] ??= { valid: 0, issue: 0, mine: null, myComment: "", issues: [] });
    if (row.status === "valid") entry.valid += 1;
    else {
      entry.issue += 1;
      entry.issues.push({ raterId: row.rater_id, comment: row.comment });
    }
    if (row.user_id === viewerId) {
      entry.mine = row.status;
      entry.myComment = row.comment;
    }
  }
  return map;
}

export interface PatientProgress {
  patientId: string;
  encounters: number;
  validated: number;
  withIssues: number;
}

/** Per patient: how many encounters have at least one verdict, and how many carry an issue. */
export async function validationProgress(gateway: Gateway): Promise<Map<string, PatientProgress>> {
  const [encounters, verdicts] = await Promise.all([
    gateway.select("encounters", {}, { columns: ["patient_id"] }),
    gateway.select("validations", { entity_type: "encounter" }),
  ]);
  const progress = new Map<string, PatientProgress>();
  for (const { patient_id } of encounters) {
    const entry = progress.get(patient_id) ?? { patientId: patient_id, encounters: 0, validated: 0, withIssues: 0 };
    entry.encounters += 1;
    progress.set(patient_id, entry);
  }
  const seen = new Map<string, { valid: boolean; issue: boolean }>();
  for (const row of verdicts) {
    const flags = seen.get(row.entity_key) ?? { valid: false, issue: false };
    if (row.status === "valid") flags.valid = true;
    else flags.issue = true;
    seen.set(row.entity_key, flags);
  }
  for (const [key, flags] of seen) {
    const entry = progress.get(key.split(":")[0]);
    if (!entry) continue;
    entry.validated += 1;
    if (flags.issue) entry.withIssues += 1;
  }
  return progress;
}
