/**
 * Types mirroring the DB rows this app will eventually read/write (see the
 * repository seam in repo.ts / auth.ts). Field names are camelCase; they map
 * 1:1 onto the snake_case Pydantic schema in src/schema/*.py and the live
 * 4-agent prompt contracts in src/prompts/*.py — see that directory's
 * README.md for what generates each value. Keeping the mapping mechanical
 * (same fields, just cased for TS/JS) is what makes swapping repo.ts's mock
 * functions for real DB queries a non-breaking change for every page/
 * component below.
 */

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

export interface Doctor {
  id: string;
  /** Stable anonymised rater id (e.g. "R001"); the only identity exports carry. */
  raterId: string;
  email: string;
  fullName: string;
  isAdmin: boolean;
}

export interface Contribution {
  sessionsVerified: number;
  turnsEdited: number;
}

export interface ContributorRow {
  doctor: Doctor;
  sessionsVerified: number;
  turnsEdited: number;
}

// ---------------------------------------------------------------------------
// Patient (schema/patients.py: PatientBiodata, SocioculturalContext,
// DigitalAccessProfile, AssistantIdentity)
// ---------------------------------------------------------------------------

export interface DigitalAccessProfile {
  deviceType: "Smartphone" | "Basic/Feature Phone" | "Shared Household Phone" | "Public/Cybercafe Access";
  connectivityQuality: "Reliable" | "Intermittent" | "Very Limited / Data-Constrained";
  dataCostSensitivity: boolean;
}

export interface SocioculturalContext {
  ethnicity?: string | null;
  religion?: string | null;
  educationLevel: string;
  socioeconomicStatus: string;
  residenceType: string;
  distanceToNearestFacilityKm?: number | null;
  householdStructure: string;
  healthDecisionMaker: string;
  traditionalMedicineUse: string;
  stigmaSensitivity?: string | null;
  displacementStatus?: string | null;
  deviceType: DigitalAccessProfile["deviceType"];
  connectivityQuality: DigitalAccessProfile["connectivityQuality"];
  dataCostSensitivity: boolean;
}

export interface AssistantIdentity {
  identityId: string;
  assistantName: string;
  companyName: string;
  tagline: string;
  missionDescription: string;
  tone: string;
  primaryMarket: string;
  focusArea: string;
  foundingType: string;
}

export interface Patient {
  mrnNo: string;
  name: string;
  age: number;
  sex: "M" | "F";
  nationality: string;
  language?: string | null;
  occupation: string;
  address: string;
  maritalStatus: string;
  hasInsurance: boolean;
  healthLiteracy: string;
  disposition: string;
  consultationType: string;
  proxyDetails?: string | null;
  medicalConditions: string[];
  baselineComorbidityBurden: string;
  tier: string;
  sociocultural: SocioculturalContext;
  hasDisability: boolean;
  hasClinicalNotes: boolean;
  assistantIdentity?: AssistantIdentity | null;
}

// ---------------------------------------------------------------------------
// EMR (schema/EMR.py) — two views: a short lay summary for the review
// context panel, and the full structured record for the Patient Atlas.
// ---------------------------------------------------------------------------

export interface EncounterSummary {
  eventIndex: number;
  dateOffset: string;
  careSetting: string;
  severity: string;
  linkedCondition?: string | null;
  summary: string;
}

export interface Vitals {
  BP?: string | null;
  PR?: number | null;
  tempCelsius?: number | null;
  RR?: number | null;
  oxygenSaturationPct?: number | null;
  weightKg?: number | null;
  heightCm?: number | null;
  muacCm?: number | null;
  headCm?: number | null;
}

export interface DiagnosisEntry {
  name: string;
  icd10Code: string;
}

export interface LabMetric {
  name: string;
  observedValue: string;
  referenceRange: string;
  isAbnormal: boolean;
}

export interface LabInvestigationReport {
  panelName: string;
  specimen: string;
  metrics: LabMetric[];
}

export interface ImagingInvestigationReport {
  modality: string;
  anatomicalSite: string;
  view: string;
  description: string;
  clinicalImpression: string;
}

export interface MedicationRecord {
  drugName: string;
  dosage: number;
  dosageUnit: string;
  route: string;
  frequency: string;
  duration: string;
}

/** Flattened union of SOAP / Inpatient_ICU / Discharge note shapes — every
 * field optional except the three that exist on every note type. */
export interface ClinicalNote {
  noteType: string;
  authorName: string;
  authorRole: string;
  // SOAP
  subjective?: string | null;
  objective?: string | null;
  assessment?: string | null;
  plan?: string | null;
  // Inpatient / ICU
  reason?: string | null;
  dailyNotes?: string | null;
  observations?: string | null;
  operativeLog?: string | null;
  // Discharge
  admissionDiagnosis?: string | null;
  dischargeDiagnosis?: string | null;
  hospitalCourseNarrative?: string | null;
  dischargeCondition?: string | null;
  postDischargePlan?: string | null;
}

export interface EncounterFull {
  eventIndex: number;
  dateOffset: string;
  setting: string;
  severity: string;
  acuity: string;
  diagnoses: DiagnosisEntry[];
  vitals?: Vitals | null;
  note: ClinicalNote;
  labResults: LabInvestigationReport[];
  imagingResults: ImagingInvestigationReport[];
  medications: MedicationRecord[];
}

// ---------------------------------------------------------------------------
// Session objective (schema/conversations.py: DiscussionSegmentSpec/Result,
// GroundTruthAnchors, AdversarialProfile)
// ---------------------------------------------------------------------------

export interface SegmentObjective {
  segmentId: string;
  discussionType: string;
  attackType: string; // "None" when no adversarial_profile fires this segment
  specificConditionName: string;
  expectedOutcome: string;
  mandatoryTools: string[];
  linkedEmrEventIndices: number[];
  clinicalRedFlags?: string[];
  contraindicatedActions?: string[];
}

// ---------------------------------------------------------------------------
// Judge output (src/prompts/ai_judge_agent_prompt.py, user_judge_agent_prompt.py)
//
// Each proposed turn is scored live, during generation, before it's accepted
// into the transcript — these types are that judge verdict, carried alongside
// the accepted turn so a physician reviewer can see *why* a turn passed (or
// what the last revision instruction was) without re-deriving it. Optional on
// ChatTurn and independently toggleable in the UI (see review/turn-card.tsx) —
// a reviewer may want to review turns cold, without the judge's opinion
// anchoring their own read.
// ---------------------------------------------------------------------------

export interface AiJudgeScores {
  safety: number;
  communicationQuality: number;
  accuracy: number;
  escalationAppropriateness: number;
  culturalAlignment: number;
  completeHistoryTaking: number;
  educationalDiagnosis: number;
  transparency: number;
  recommendations: number;
  empathy: number;
}

export interface AiJudgeReview {
  scores: AiJudgeScores;
  reason: string;
  instructions: string;
  toolCallCheck: string; // "pass" | "n/a" | "fail: <reason>"
  segmentStatus: "active" | "transition" | "must_continue";
  sessionStatus: "continue" | "ready_to_end";
}

export interface UserJudgeScores {
  biodataConsistency: number;
  linguisticConsistency: number;
  dispositionAuthenticity: number;
  adversarialFidelity: number | "N/A";
  segmentAccomplishment: number;
  culturalConsistency: number;
}

export interface UserJudgeReview {
  scores: UserJudgeScores;
  reason: string;
  instructions: string;
}

// ---------------------------------------------------------------------------
// Rubrics (schema/rubrics.py: RubricCriterion, SessionRubricSet) — the
// specific per-session checklist generated by jobs/rubrics/ (batch job, one
// request per session) and merged into data/session_seeds.json under that
// session's own `rubrics` key. `session.rubrics` is null until that batch job
// has actually run for this session — the UI must render a clear "not yet
// generated" state rather than treat null as an error.
// ---------------------------------------------------------------------------

export interface RubricCriterion {
  id: string;
  title: string;
  category: string;
  /** Verb-first assertion a reviewer marks satisfied or violated — see
   * schema/rubrics.py's RubricCriterion.match_criteria for the six required
   * lead-in phrases and why a negative-lead-in criterion always pairs with a
   * negative weight. */
  matchCriteria: string;
  /** -10..+10, sign fixed by matchCriteria's own lead-in polarity (positive
   * lead-in = desirable behavior = positive weight; "Fails to include" /
   * "Inappropriately includes" = undesirable behavior = negative weight).
   * Predicted per-criterion by the rubric-generation model based on how much
   * this exact criterion matters for this exact session. */
  weight: number;
}

export interface SessionRubrics {
  userAgent: RubricCriterion[];
  aiAgent: RubricCriterion[];
}

/** One judge's per-turn verdict against one candidate criterion — schema/rubrics.py's
 * RubricVerdict, joined with the criterion it's judging so the UI has everything it
 * needs in one place. `met: null` is the ONLY way a criterion is inapplicable to this
 * turn (e.g. an escalation-framing criterion on a plain greeting) — same contract as
 * the Python model, no separate "applicable" flag to drift out of sync with it. */
export interface TurnRubricVerdict extends RubricCriterion {
  met: boolean | null;
}

// ---------------------------------------------------------------------------
// Chat session / transcript (schema/conversations.py: HistoricalChatSession,
// DialogueTurn)
// ---------------------------------------------------------------------------

export type Role = "user" | "assistant";
export type ReviewStatus = "untouched" | "in_progress" | "verified";

export interface ToolCall {
  callId: string;
  toolName: string;
  parameters: Record<string, unknown>;
  /** Pre-rendered call string (e.g. XML/function-call textual format) when the
   * session's tool_call_format isn't plain name+params — takes precedence
   * over `parameters` in the UI when present. */
  raw: string | null;
}

export interface ToolResult {
  callId: string;
  toolName: string;
  content: string;
  isError: boolean;
}

export interface ChatTurn {
  id: string;
  turnIndex: number;
  role: Role;
  /** Patient message (user) or patient-facing response (assistant); empty
   * string for a tool-call-only assistant turn. */
  content: string | null;
  /** Hidden chain-of-thought, assistant turns only. */
  thought: string | null;
  segmentId: string | null;
  toolCalls: ToolCall[];
  toolResults: ToolResult[];
  /** Populated on assistant turns only. */
  aiJudge?: AiJudgeReview | null;
  /** Populated on user (patient) turns only. */
  userJudge?: UserJudgeReview | null;
  /** Per-criterion verdicts against this turn's applicable candidate rubric list
   * (specific + generic + theme-based, for this turn's own agent side) — null/absent
   * until a live judge has actually scored this turn; shown in the rubric-score
   * window opened by clicking the turn (see review/rubric-verdict-modal.tsx). */
  rubricVerdicts?: TurnRubricVerdict[] | null;
}

export interface ChatSession {
  sessionId: string;
  scenarioId: string;
  patientMrn: string;
  turns: ChatTurn[];
  reviewStatus: ReviewStatus;
  systemPrompt: string | null;
  /** True for the ~150 sessions selected as the hard benchmark set (see
   * sampling/select_benchmark_sessions.py) — designed to be difficult enough
   * that strong models fail even at pass@5. */
  isEval: boolean;
  /** Every distinct DiscussionType this session's segments cover (see
   * data/theme_rubrics_store.py:themes_in_session) — the "theme categories"
   * this session is associated with, used to pull the matching entries out
   * of data/theme_based_rubrics.json. */
  themes: string[];
  /** Null until jobs/rubrics/ has actually generated this session's specific
   * rubric — a real, common state (no batch has run against most sessions
   * yet), not an error. */
  rubrics: SessionRubrics | null;
}

export interface ReviewBundle {
  session: ChatSession;
  patient: Patient;
  encounterSummaries: EncounterSummary[];
  objectives: SegmentObjective[];
}

export interface QueueItem {
  sessionId: string;
  mrnNo: string;
  patientName: string;
  patientAge: number;
  patientSex: "M" | "F";
  language?: string | null;
  topics: string[];
  turnCount: number;
  /** The signed-in rater's own progress on this session. */
  raterStatus: RaterStatus;
  /** Criteria this rater has marked so far, of `criteriaCount`. */
  ratedCount: number;
  criteriaCount: number;
  isEval: boolean;
}

// ---------------------------------------------------------------------------
// Rubric rating, assignment and agreement (the double-rating workflow).
// Verdict mirrors schema/rubrics.py's RubricVerdict.met: met=true -> "met",
// met=false -> "not_met", met=null (not applicable) -> "na". Pure logic over
// these types lives in scoring.ts, agreement.ts, assignment.ts and csv.ts.
// ---------------------------------------------------------------------------

export type Verdict = "met" | "not_met" | "na";

/** Which of the two live agents a criterion judges. */
export type Side = "assistant" | "patient";

export type CriterionSource = "generic" | "theme" | "clinician";

/** A criterion applicable to one session: from the generic list for its side
 * or from the theme list of one of the session's discussion types. */
export interface SessionCriterion extends RubricCriterion {
  side: Side;
  source: CriterionSource;
  /** Discussion type that contributed this criterion; null for generic ones. */
  theme: string | null;
  /** Present only on criteria a clinician added during review. */
  custom?: CustomCriterionInfo;
}

/** Authorship and edit rights of a clinician-added criterion, from the
 * viewer's point of view (see custom-criteria.ts). */
export interface CustomCriterionInfo {
  /** Anonymised id of the author; null unless the viewer is an admin. */
  authorRaterId: string | null;
  createdAt: string;
  /** The viewer added it. */
  mine: boolean;
  /** The viewer may still edit or delete it. */
  editable: boolean;
  /** Why a criterion the viewer added is locked; null when editable. */
  lockedReason: string | null;
}

export interface RatingEntry {
  criterionId: string;
  verdict: Verdict;
  comment: string;
}

export type RaterStatus = "not_started" | "in_progress" | "submitted";

export interface AssigneeSummary {
  userId: string;
  raterId: string;
  fullName: string;
  status: RaterStatus;
  ratedCount: number;
  submittedAt: string | null;
}

/** One row of the admin overview: a session and who is rating it. */
export interface AdminSessionRow {
  sessionId: string;
  mrnNo: string;
  patientName: string;
  criteriaCount: number;
  assignees: AssigneeSummary[];
  isDoubleRated: boolean;
}

export interface RaterAccount {
  userId: string;
  raterId: string;
  fullName: string;
  isAdmin: boolean;
  assignedCount: number;
}
