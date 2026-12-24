/** Row shapes of every table (snake_case, as stored). JSON columns are already parsed. */
import type { ConversationRecord, PatientBundle, Role } from "../types.ts";
import type { Origin } from "../provenance.ts";
import type { TableName } from "./schema.ts";

export interface ProfileRow {
  id: string;
  rater_id: string;
  email: string;
  full_name: string;
  role: Role;
  engineer_view: boolean;
  created_at: string;
}

export interface CredentialRow {
  user_id: string;
  password_hash: string;
}

export interface PatientRow {
  patient_id: string;
  cohort: string;
  name: string;
  age: number | null;
  sex: string | null;
  nationality: string | null;
  tier: string | null;
  /** The bundle without its encounters. */
  data: Omit<PatientBundle, "encounters">;
  imported_at: string;
}

export interface EncounterRow {
  patient_id: string;
  event_index: number;
  offset_days: number | null;
  setting: string | null;
  severity: string | null;
  linked_condition: string | null;
  data: Record<string, unknown>;
}

export interface ConversationRow {
  session_key: string;
  patient_id: string;
  session_id: string;
  is_fixture: boolean;
  turn_count: number;
  segment_count: number;
  themes: string[];
  record: ConversationRecord;
  imported_at: string;
}

export type ConversationSummaryRow = Omit<ConversationRow, "record">;

export type EditEntityType = "encounter" | "turn" | "criterion" | "brief";

export interface RecordEditRow {
  id: string;
  /** The patient (EMR edits) or the conversation key (chat edits) the edit belongs to. */
  scope: string;
  entity_type: EditEntityType;
  entity_key: string;
  field: string;
  original: unknown;
  edited: unknown;
  reason: string;
  /** Always `clinician_edit`: a correction linked to the original by `entity_type` and `entity_key`. */
  origin: Origin;
  user_id: string;
  rater_id: string;
  created_at: string;
}

export type ValidationStatus = "valid" | "issue";
export type ValidationEntityType = "encounter" | "lab" | "imaging" | "medication";

export interface ValidationRow {
  /** The patient the record belongs to. */
  scope: string;
  entity_type: ValidationEntityType;
  entity_key: string;
  user_id: string;
  rater_id: string;
  status: ValidationStatus;
  comment: string;
  updated_at: string;
}

export interface AssignmentRow {
  session_key: string;
  user_id: string;
  assigned_by: string | null;
  assigned_at: string;
}

export interface TurnRatingRow {
  session_key: string;
  user_id: string;
  turn_index: number;
  criterion_id: string;
  rater_id: string;
  side: "assistant" | "patient";
  weight: number;
  verdict: "met" | "not_met" | "na";
  comment: string;
  created_at: string;
  updated_at: string;
}

export interface SubmissionRow {
  session_key: string;
  user_id: string;
  rater_id: string;
  submitted_at: string;
}

export interface CustomCriterionRow {
  id: string;
  session_key: string;
  seq: number;
  turn_index: number;
  segment_id: string;
  side: "assistant" | "patient";
  category: string;
  title: string;
  match_criteria: string;
  weight: number;
  /** Always `clinician_added`: a criterion with no original in the corpus. */
  origin: Origin;
  user_id: string;
  rater_id: string;
  created_at: string;
  updated_at: string;
}

/** A message a doctor wrote into a conversation; it is shown after `after_turn_index`. */
export interface AddedTurnRow {
  id: string;
  session_key: string;
  seq: number;
  /** The message's own index: large, so it can never meet a corpus message's. */
  turn_index: number;
  /** The message it follows (a corpus message or another added one). */
  after_turn_index: number;
  segment_id: string;
  role: "user" | "assistant";
  content: string;
  /** Why it was added. */
  reason: string;
  /** Always `clinician_added`. */
  origin: Origin;
  user_id: string;
  rater_id: string;
  created_at: string;
  updated_at: string;
}

export interface CounterRow {
  name: string;
  value: number;
}

export interface RowByTable {
  profiles: ProfileRow;
  credentials: CredentialRow;
  patients: PatientRow;
  encounters: EncounterRow;
  conversations: ConversationRow;
  record_edits: RecordEditRow;
  validations: ValidationRow;
  assignments: AssignmentRow;
  turn_ratings: TurnRatingRow;
  submissions: SubmissionRow;
  custom_criteria: CustomCriterionRow;
  added_turns: AddedTurnRow;
  counters: CounterRow;
}

export type Row<T extends TableName> = RowByTable[T];
