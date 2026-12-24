/**
 * Stores a doctor's edit beside the original. The server looks the original up
 * itself (a client never supplies it), refuses fields that are not plain values
 * and requires a reason, so every change has a who, a when and a why.
 */
import { randomUUID } from "node:crypto";
import { getAtPath } from "./edit-overlay.ts";
import { briefKey, criterionKey, getConversationRow, turnKey } from "./corpus.ts";
import { ORIGIN_EDIT } from "./provenance.ts";
import { ReviewError } from "./review-error.ts";
import { selectOne, type Gateway } from "./store/gateway.ts";
import type { EditEntityType, RecordEditRow } from "./store/rows.ts";
import { isEngineerOnly } from "./turn-criteria.ts";
import type { Criterion, Doctor } from "./types.ts";

export const MIN_REASON_LENGTH = 3;
export const MAX_REASON_LENGTH = 500;
export const MAX_EDIT_TEXT_LENGTH = 20000;
const LOCKED_ENCOUNTER_FIELDS = ["event_index", "offset_days", "metadata.event_index", "metadata.date_offset"];
const CRITERION_FIELDS = ["title", "match_criteria", "weight"];
const MAX_CRITERION_WEIGHT = 10;

export interface EditRequest {
  entityType: EditEntityType;
  entityKey: string;
  field: string;
  value: unknown;
  reason: string;
}

interface Target {
  scope: string;
  original: unknown;
}

function isPlainValue(value: unknown): value is string | number | boolean {
  return ["string", "number", "boolean"].includes(typeof value);
}

async function encounterTarget(gateway: Gateway, request: EditRequest): Promise<Target> {
  const [patientId, event] = request.entityKey.split(":");
  const row = await selectOne(gateway, "encounters", { patient_id: patientId, event_index: Number(event) });
  if (!row) throw new ReviewError(404, "That record does not exist.");
  if (LOCKED_ENCOUNTER_FIELDS.includes(request.field)) throw new ReviewError(400, "That field cannot be edited.");
  return { scope: patientId, original: getAtPath(row.data, request.field) };
}

export async function mayEditConversation(gateway: Gateway, doctor: Doctor, key: string): Promise<boolean> {
  if (doctor.isAdmin) return true;
  return (await gateway.count("assignments", { session_key: key, user_id: doctor.id })) > 0;
}

async function conversationTarget(gateway: Gateway, doctor: Doctor, request: EditRequest): Promise<Target> {
  const [key, part] = request.entityKey.split("#");
  const row = await getConversationRow(gateway, key);
  if (!row) throw new ReviewError(404, "That conversation does not exist.");
  if (!(await mayEditConversation(gateway, doctor, key))) {
    throw new ReviewError(403, "Only the raters assigned to this conversation can edit it.");
  }
  const { record } = row;
  if (request.entityType === "turn") {
    const turn = record.turns.find((candidate) => turnKey(key, candidate.index) === request.entityKey);
    if (!turn || request.field !== "content") throw new ReviewError(400, "Only a message's text can be edited.");
    return { scope: key, original: turn.content };
  }
  if (request.entityType === "brief") {
    const segment = record.segments.find((candidate) => briefKey(key, candidate.segment_id) === request.entityKey);
    if (!segment || request.field !== "brief") throw new ReviewError(400, "Only the brief text can be edited.");
    return { scope: key, original: segment.brief };
  }
  const criterion = record.segments
    .flatMap((segment) => [...(segment.rubric?.ai_agent ?? []), ...(segment.rubric?.user_agent ?? [])])
    .find((candidate) => criterionKey(key, candidate.id) === request.entityKey);
  if (!criterion || !CRITERION_FIELDS.includes(request.field)) throw new ReviewError(400, "That criterion field cannot be edited.");
  refuseUneditableCriterion(criterion, doctor);
  await refuseIfAnotherRaterMarkedIt(gateway, doctor, { key, criterionId: criterion.id });
  return { scope: key, original: (criterion as unknown as Record<string, unknown>)[request.field] };
}

/** A code criterion is decided by a program, and an engineering one is hidden unless the viewer has the engineering view. */
function refuseUneditableCriterion(criterion: Criterion, doctor: Doctor): void {
  if (criterion.origin === "code") throw new ReviewError(400, "An auto-verified criterion is a rule on the tool calls; it cannot be reworded here.");
  if (isEngineerOnly(criterion.category) && !doctor.isEngineer) throw new ReviewError(404, "That criterion does not exist.");
}

/** Once the other rater has marked a criterion, rewording it would change what they marked. */
async function refuseIfAnotherRaterMarkedIt(gateway: Gateway, doctor: Doctor, which: { key: string; criterionId: string }): Promise<void> {
  const marks = await gateway.select("turn_ratings", { session_key: which.key, criterion_id: which.criterionId }, { columns: ["user_id"] });
  if (marks.some((mark) => mark.user_id !== doctor.id)) {
    throw new ReviewError(409, "The other rater has already marked this criterion, so its wording is fixed.");
  }
}

function checkCriterionWeight(request: EditRequest): void {
  if (request.entityType !== "criterion" || request.field !== "weight") return;
  const { value } = request;
  const valid = typeof value === "number" && Number.isInteger(value) && value !== 0 && Math.abs(value) <= MAX_CRITERION_WEIGHT;
  if (!valid) throw new ReviewError(400, `Weight must be a whole number from -${MAX_CRITERION_WEIGHT} to ${MAX_CRITERION_WEIGHT}, not 0.`);
}

function checkValue(original: unknown, value: unknown): void {
  if (!isPlainValue(value) || typeof value !== typeof original) {
    throw new ReviewError(400, "The new value must be the same kind of value as the original (text, number or flag).");
  }
  if (typeof value === "string" && (value.trim() === "" || value.length > MAX_EDIT_TEXT_LENGTH)) {
    throw new ReviewError(400, `Text must be between 1 and ${MAX_EDIT_TEXT_LENGTH} characters.`);
  }
  if (typeof value === "number" && !Number.isFinite(value)) throw new ReviewError(400, "The number is not valid.");
}

export function checkReason(reason: unknown): string {
  const text = typeof reason === "string" ? reason.trim() : "";
  if (text.length < MIN_REASON_LENGTH || text.length > MAX_REASON_LENGTH) {
    throw new ReviewError(400, `Say why you are changing it (${MIN_REASON_LENGTH} to ${MAX_REASON_LENGTH} characters).`);
  }
  return text;
}

export async function recordEdit(gateway: Gateway, doctor: Doctor, request: EditRequest): Promise<RecordEditRow> {
  const reason = checkReason(request.reason);
  const target =
    request.entityType === "encounter"
      ? await encounterTarget(gateway, request)
      : await conversationTarget(gateway, doctor, request);
  if (target.original === undefined) throw new ReviewError(404, "That field does not exist on the record.");
  checkValue(target.original, request.value);
  checkCriterionWeight(request);
  const row: RecordEditRow = {
    id: randomUUID(),
    scope: target.scope,
    entity_type: request.entityType,
    entity_key: request.entityKey,
    field: request.field,
    original: target.original,
    edited: typeof request.value === "string" ? request.value.trim() : request.value,
    reason,
    origin: ORIGIN_EDIT,
    user_id: doctor.id,
    rater_id: doctor.raterId,
    created_at: new Date().toISOString(),
  };
  await gateway.insert("record_edits", row);
  return row;
}

export interface EditHistoryItem {
  id: string;
  field: string;
  original: unknown;
  edited: unknown;
  reason: string;
  raterId: string;
  createdAt: string;
}

export async function editHistory(gateway: Gateway, entityType: EditEntityType, entityKey: string): Promise<EditHistoryItem[]> {
  const rows = await gateway.select(
    "record_edits",
    { entity_type: entityType, entity_key: entityKey },
    { orderBy: [["created_at", "desc"]] },
  );
  return rows.map((row) => ({
    id: row.id,
    field: row.field,
    original: row.original,
    edited: row.edited,
    reason: row.reason,
    raterId: row.rater_id,
    createdAt: row.created_at,
  }));
}
