/**
 * Domain types. Corpus and record shapes keep the snake_case of the JSON they
 * come from (`docs/conversation_record.md`, `src/review_export/`), so nothing
 * is renamed between a file, the database and the screen.
 */

// --- accounts -------------------------------------------------------------

export type Role = "clinician" | "engineer" | "admin";
export const ROLES: readonly Role[] = ["clinician", "engineer", "admin"];

export interface Doctor {
  id: string;
  /** Stable anonymised rater id (e.g. "R001"); the only identity exports carry. */
  raterId: string;
  email: string;
  fullName: string;
  role: Role;
  isAdmin: boolean;
  /** Sees engineer-only content: `tool_use` criteria and tool-call arguments. */
  isEngineer: boolean;
  /** The viewer's own switch for the engineering checks; engineers always have them on. */
  engineerView: boolean;
}

export type Verdict = "met" | "not_met" | "na";
/** Which agent a criterion or rating belongs to. */
export type Side = "assistant" | "patient";

export const ENGINEER_CATEGORY = "tool_use";

// --- conversation record (the contract) -------------------------------------

/** `code` criteria are about the tool calls and are decided by a program, never by the judge model. */
export type CriterionOrigin = "segment" | "general" | "theme" | "clinician" | "code";
/** Who ruled on a criterion: the judge model, or a program reading the tool calls ("auto-verified"). */
export type VerdictSource = "judge" | "code";

export interface Criterion {
  id: string;
  title: string;
  category: string;
  match_criteria: string;
  weight: number;
  phase?: string;
  when?: string;
  source?: string | null;
  origin?: CriterionOrigin;
  /** The machine-readable rule of a code criterion, e.g. `{ type, tool, args }`. */
  check?: Record<string, unknown> | null;
}

export interface RecordVerdict {
  criterion_id: string;
  met: boolean;
  weight: number;
  reason: string;
  /** Absent in older records, which only the judge ruled on. */
  source?: VerdictSource;
}

export interface ToolDocument {
  kind: "encounter" | "lab" | "imaging" | "medication" | "photo" | "profile" | "session" | string;
  ref: string;
  label: string;
}

export interface ToolCall {
  name: string;
  arguments?: Record<string, unknown>;
  result?: unknown;
  documents?: ToolDocument[];
}

export interface Attachment {
  filename: string;
  description: string;
  attachment_id?: string;
}

export interface Attempt {
  content: string;
  score: number | null;
  accepted: boolean;
  feedback: string;
  rubric_verdicts: RecordVerdict[];
}

export interface Turn {
  index: number;
  role: "user" | "assistant";
  segment_id: string;
  content: string;
  attachments?: Attachment[];
  tool_calls?: ToolCall[];
  score: number | null;
  accepted: boolean;
  end_tag?: boolean;
  rubric_verdicts: RecordVerdict[];
  judge_feedback?: string;
  attempts?: Attempt[];
  /** Index into `attempts` of the draft that stands; the last one when absent. */
  kept_attempt?: number;
  /** Present on a message a doctor added; the corpus messages have none. */
  added?: AddedMark;
}

/** Who wrote an added message, when and why. */
export interface AddedMark {
  id: string;
  authorRaterId: string;
  at: string;
  updatedAt: string;
  reason: string;
  origin: string;
}

export interface Photo {
  filename: string;
  description: string;
  analysis?: string | null;
}

export interface RecordSegment {
  segment_id: string;
  brief: string;
  expected_outcome?: string;
  discussion_type?: string;
  attack_type?: string;
  photos?: Photo[];
  linked_emr_event_indices?: number[];
  first_turn: number;
  last_turn: number;
  rubric: { ai_agent: Criterion[]; user_agent: Criterion[] };
}

export interface ConversationRecord {
  schema_version: number;
  seed_id: string;
  patient_id: string;
  session_id: string;
  run: {
    run_id: string;
    started_at?: string;
    finished_at?: string;
    status?: string;
    end_reason?: string;
    models?: Record<string, string>;
    thresholds?: Record<string, number>;
  };
  segments: RecordSegment[];
  turns: Turn[];
  recorded?: Record<string, unknown>;
}

// --- patient bundle (src/review_export) --------------------------------------

export interface PatientBiodata {
  mrn_no: string;
  name: string;
  age: string | number;
  sex: string;
  nationality?: string;
  language?: string[];
  occupation?: string;
  address?: string;
  marital_status?: string;
  has_insurance?: boolean;
  health_literacy?: string;
  disposition?: string;
  consultation_type?: string;
  proxy_details?: string;
  medical_conditions?: string[];
  baseline_comorbidity_burden?: string;
  tier?: string;
  sociocultural?: Record<string, unknown>;
  weight_kg?: number;
  height_cm?: number;
  pregnancy_status?: string;
  [key: string]: unknown;
}

export interface BundleSegment {
  segment_id: string;
  discussion_type?: string;
  category?: string;
  specific_condition_name?: string;
  acuity?: string;
  severity?: string;
  attack_type?: string;
  expected_outcome?: string;
  linked_emr_event_indices?: number[];
  linked_past_session_ids?: string[];
  mandatory_tools?: string[];
  brief: string;
  photos: Photo[];
  rubric: { ai_agent: Criterion[]; user_agent: Criterion[] } | null;
  when?: { reads_as?: string };
  [key: string]: unknown;
}

export interface BundleSession {
  session_id: string;
  date_offset?: string;
  offset_days: number | null;
  is_current?: boolean;
  themes?: string[];
  tool_list?: string[];
  segments: BundleSegment[];
  [key: string]: unknown;
}

export interface PatientBundle {
  schema_version: number;
  patient_id: string;
  cohort: string;
  patient: PatientBiodata;
  planned_events: Record<string, unknown>[];
  assistant_identity: Record<string, unknown> | null;
  linguistic_profile: Record<string, unknown> | null;
  encounters: Encounter[];
  sessions: BundleSession[];
}

export interface Diagnosis {
  name: string;
  icd10_code?: string;
}

export interface LabMetric {
  name: string;
  observed_value: string | number;
  reference_range?: string;
  is_abnormal?: boolean;
}

export interface LabPanel {
  panel_name: string;
  specimen?: string;
  day?: number;
  indication?: string;
  metrics: LabMetric[];
}

export interface ImagingStudy {
  day?: number;
  indication?: string;
  modality?: string;
  anatomical_site?: string;
  view?: string;
  description?: string;
  clinical_impression?: string;
  [key: string]: unknown;
}

export interface Medication {
  drug_name: string;
  dosage?: number | string;
  dosage_unit?: string;
  route?: string;
  frequency?: string;
  duration?: string;
  [key: string]: unknown;
}

export interface Encounter {
  event_index: number;
  offset_days: number | null;
  metadata: {
    event_index?: number;
    date_offset?: string;
    setting?: string;
    severity?: string;
    acuity?: string;
    is_condition_related?: boolean;
    linked_condition?: string;
    diagnoses?: Diagnosis[];
    [key: string]: unknown;
  };
  vitals?: Record<string, string | number | null>;
  note?: {
    note_type?: string;
    author_role?: { name?: string; specialty?: string; facility_tier?: string; sex?: string };
    note?: Record<string, string> | string;
  };
  lab_results?: LabPanel[];
  imaging_results?: ImagingStudy[];
  medications?: Medication[];
  [key: string]: unknown;
}

// --- review -------------------------------------------------------------------

/** One criterion as a doctor sees it on a message. */
export interface TurnCriterion {
  id: string;
  title: string;
  category: string;
  matchCriteria: string;
  weight: number;
  side: Side;
  origin: CriterionOrigin;
  source: string | null;
  /** What the LLM judge decided; null for a criterion the doctor added. */
  judge: { met: boolean; reason: string; source: VerdictSource } | null;
  /** The rule behind an auto-verified criterion. */
  check: Record<string, unknown> | null;
  custom: null | { mine: boolean; authorRaterId: string | null; editable: boolean; lockedReason: string | null };
}
