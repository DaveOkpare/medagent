/**
 * Which criteria a doctor sees on a message, and how they look: the judge's
 * verdicts for that turn (`rubric_verdicts`), joined to the segment's rubric
 * for the wording, plus any criteria doctors added to that message. Engineer-only
 * criteria (`tool_use`) and tool-call arguments are removed unless the viewer has
 * the engineer view on (an engineer always does; anyone else can switch it on).
 */
import { ENGINEER_CATEGORY } from "./types.ts";
import type {
  Attempt,
  ConversationRecord,
  Criterion,
  CriterionOrigin,
  RecordVerdict,
  Role,
  Side,
  ToolCall,
  Turn,
  TurnCriterion,
} from "./types.ts";
import type { CustomCriterionRow } from "./store/rows.ts";

export function sideOfTurn(turn: Pick<Turn, "role">): Side {
  return turn.role === "user" ? "patient" : "assistant";
}

/** Which draft of a turn stands: the recorded one, else the last. */
export function keptAttemptIndex(turn: Pick<Turn, "attempts" | "kept_attempt">): number {
  return turn.kept_attempt ?? Math.max(0, (turn.attempts?.length ?? 1) - 1);
}

export function isEngineerOnly(category: string): boolean {
  return category === ENGINEER_CATEGORY;
}

/**
 * Whether marking a criterion is optional for this role. A doctor who switches the engineer view on may mark
 * the engineering checks, but submitting a review never waits on them; for an engineer they are the job.
 */
export function isOptionalFor(role: Role, category: string): boolean {
  return isEngineerOnly(category) && role !== "engineer";
}

export interface IndexedCriterion {
  criterion: Criterion;
  side: Side;
  segmentId: string;
}

/** Every criterion of every segment, by its (session-unique) id. */
export function indexCriteria(record: ConversationRecord): Map<string, IndexedCriterion> {
  const index = new Map<string, IndexedCriterion>();
  for (const segment of record.segments) {
    for (const criterion of segment.rubric?.ai_agent ?? []) {
      index.set(criterion.id, { criterion, side: "assistant", segmentId: segment.segment_id });
    }
    for (const criterion of segment.rubric?.user_agent ?? []) {
      index.set(criterion.id, { criterion, side: "patient", segmentId: segment.segment_id });
    }
  }
  return index;
}

function originOf(criterion: Criterion): CriterionOrigin {
  return criterion.origin ?? "segment";
}

export function fromVerdict(verdict: RecordVerdict, indexed: IndexedCriterion | undefined, side: Side): TurnCriterion {
  const criterion = indexed?.criterion;
  return {
    id: verdict.criterion_id,
    title: criterion?.title ?? verdict.criterion_id,
    category: criterion?.category ?? "unknown",
    matchCriteria: criterion?.match_criteria ?? "",
    weight: criterion?.weight ?? verdict.weight,
    side: indexed?.side ?? side,
    origin: criterion ? originOf(criterion) : "segment",
    source: criterion?.source ?? null,
    judge: { met: verdict.met, reason: verdict.reason, source: verdict.source ?? "judge" },
    check: criterion?.check ?? null,
    custom: null,
  };
}

export interface CustomViewer {
  userId: string;
  isAdmin: boolean;
}

export function fromCustom(row: CustomCriterionRow, viewer: CustomViewer, locked: string | null): TurnCriterion {
  const mine = row.user_id === viewer.userId;
  return {
    id: row.id,
    title: row.title,
    category: row.category,
    matchCriteria: row.match_criteria,
    weight: row.weight,
    side: row.side,
    origin: "clinician",
    source: null,
    judge: null,
    check: null,
    custom: {
      mine,
      authorRaterId: viewer.isAdmin || mine ? row.rater_id : null,
      editable: mine && locked === null,
      lockedReason: mine ? locked : null,
    },
  };
}

/** Judge verdicts first (strongest weight first), then the doctors' own additions. */
export function criteriaForTurn(
  turn: Turn,
  index: Map<string, IndexedCriterion>,
  custom: TurnCriterion[],
): TurnCriterion[] {
  const side = sideOfTurn(turn);
  const judged = turn.rubric_verdicts
    .map((verdict) => fromVerdict(verdict, index.get(verdict.criterion_id), side))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight) || a.id.localeCompare(b.id));
  return [...judged, ...custom];
}

export function visibleCriteria(criteria: TurnCriterion[], isEngineer: boolean): TurnCriterion[] {
  return isEngineer ? criteria : criteria.filter((criterion) => !isEngineerOnly(criterion.category));
}

function stripVerdicts(verdicts: RecordVerdict[], index: Map<string, IndexedCriterion>): RecordVerdict[] {
  return verdicts.filter((verdict) => !isEngineerOnly(index.get(verdict.criterion_id)?.criterion.category ?? ""));
}

function redactToolCall(call: ToolCall): ToolCall {
  return { name: call.name, documents: call.documents };
}

function redactAttempt(attempt: Attempt, index: Map<string, IndexedCriterion>): Attempt {
  return { ...attempt, rubric_verdicts: stripVerdicts(attempt.rubric_verdicts, index) };
}

/**
 * The record as a non-engineer may see it: engineer-only criteria are removed
 * from every rubric and verdict list, and tool calls keep only their name and
 * the documents they opened (no arguments, no raw results).
 */
export function redactForClinician(record: ConversationRecord): ConversationRecord {
  const index = indexCriteria(record);
  const keep = (list: Criterion[] | undefined): Criterion[] =>
    (list ?? []).filter((criterion) => !isEngineerOnly(criterion.category));
  return {
    ...record,
    segments: record.segments.map((segment) => ({
      ...segment,
      rubric: { ai_agent: keep(segment.rubric?.ai_agent), user_agent: keep(segment.rubric?.user_agent) },
    })),
    turns: record.turns.map((turn) => ({
      ...turn,
      rubric_verdicts: stripVerdicts(turn.rubric_verdicts, index),
      tool_calls: turn.tool_calls?.map(redactToolCall),
      attempts: turn.attempts?.map((attempt) => redactAttempt(attempt, index)),
    })),
  };
}
