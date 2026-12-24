/**
 * Rating a conversation message by message. For every message a doctor sees
 * the criteria that applied to it (the judge's `rubric_verdicts`, plus the
 * criteria doctors added), marks each met / not met / not applicable, and
 * finally submits. A rater only ever reads their own marks.
 */
import {
  checkCanAdd,
  checkCanModify,
  customCriterionId,
  titleFromText,
  validateCustomCriterionInput,
  type Permission,
} from "./custom-criteria.ts";
import { getConversation, type ConversationView } from "./corpus.ts";
import { ReviewError } from "./review-error.ts";
import { selectOne, type Gateway } from "./store/gateway.ts";
import type { CustomCriterionRow, TurnRatingRow } from "./store/rows.ts";
import { ORIGIN_ADDED } from "./provenance.ts";
import { criteriaForTurn, fromCustom, indexCriteria, isOptionalFor, sideOfTurn, visibleCriteria } from "./turn-criteria.ts";
import type { Doctor, TurnCriterion, Verdict } from "./types.ts";

export const MAX_COMMENT_LENGTH = 1000;
export const VERDICTS: readonly Verdict[] = ["met", "not_met", "na"];

export const ratingKey = (turnIndex: number, criterionId: string): string => `${turnIndex}:${criterionId}`;

export interface MyRating {
  verdict: Verdict;
  comment: string;
}

export interface ReviewState {
  assigned: boolean;
  submittedAt: string | null;
  /** Criteria per message index, already limited to what this viewer may see. */
  criteria: Record<number, TurnCriterion[]>;
  ratings: Record<string, MyRating>;
  progress: { total: number; rated: number };
  otherSubmitted: number;
}

async function requireView(gateway: Gateway, key: string, doctor: Doctor): Promise<ConversationView> {
  const view = await getConversation(gateway, key, doctor.isEngineer);
  if (!view) throw new ReviewError(404, "Conversation not found.");
  return view;
}

async function requireAssigned(gateway: Gateway, key: string, doctor: Doctor): Promise<void> {
  if ((await gateway.count("assignments", { session_key: key, user_id: doctor.id })) === 0) {
    throw new ReviewError(403, "This conversation is not assigned to you.");
  }
}

async function submittedUserIds(gateway: Gateway, key: string): Promise<string[]> {
  return (await gateway.select("submissions", { session_key: key })).map((row) => row.user_id);
}

async function raterCountsByCriterion(gateway: Gateway, key: string): Promise<Map<string, Set<string>>> {
  const rows = await gateway.select("turn_ratings", { session_key: key }, { columns: ["criterion_id", "user_id"] });
  const raters = new Map<string, Set<string>>();
  for (const row of rows) raters.set(row.criterion_id, (raters.get(row.criterion_id) ?? new Set()).add(row.user_id));
  return raters;
}

function lockOf(
  row: CustomCriterionRow,
  doctor: Doctor,
  raters: Map<string, Set<string>>,
  submitted: string[],
): string | null {
  const others = [...(raters.get(row.id) ?? [])].filter((id) => id !== doctor.id).length;
  const permission = checkCanModify({
    authorUserId: row.user_id,
    viewerUserId: doctor.id,
    otherRatersWhoRated: others,
    viewerHasSubmitted: submitted.includes(doctor.id),
  });
  return permission.ok ? null : permission.reason;
}

function groupCriteria(view: ConversationView, custom: TurnCriterion[][], doctor: Doctor): Record<number, TurnCriterion[]> {
  const index = indexCriteria(view.record);
  const out: Record<number, TurnCriterion[]> = {};
  view.record.turns.forEach((turn, position) => {
    const all = criteriaForTurn(turn, index, custom[position] ?? []);
    out[turn.index] = visibleCriteria(all, doctor.isEngineer);
  });
  return out;
}

export async function getReviewState(gateway: Gateway, doctor: Doctor, key: string): Promise<ReviewState> {
  const view = await requireView(gateway, key, doctor);
  const [assigned, customRows, submitted, raters, mine] = await Promise.all([
    gateway.count("assignments", { session_key: key, user_id: doctor.id }),
    gateway.select("custom_criteria", { session_key: key }, { orderBy: [["seq", "asc"]] }),
    submittedUserIds(gateway, key),
    raterCountsByCriterion(gateway, key),
    gateway.select("turn_ratings", { session_key: key, user_id: doctor.id }),
  ]);
  const customByTurn = view.record.turns.map((turn) =>
    customRows
      .filter((row) => row.turn_index === turn.index)
      .map((row) => fromCustom(row, { userId: doctor.id, isAdmin: doctor.isAdmin }, lockOf(row, doctor, raters, submitted))),
  );
  const criteria = groupCriteria(view, customByTurn, doctor);
  const ratings: Record<string, MyRating> = {};
  for (const row of mine) ratings[ratingKey(row.turn_index, row.criterion_id)] = { verdict: row.verdict, comment: row.comment };
  // The engineering checks are optional for a doctor who switched them on, so submitting never waits on them.
  const required = Object.entries(criteria).map(([turn, list]) => ({ turn: Number(turn), list: list.filter((c) => !isOptionalFor(doctor.role, c.category)) }));
  const total = required.reduce((sum, { list }) => sum + list.length, 0);
  const rated = required.reduce((sum, { turn, list }) => sum + list.filter((c) => ratings[ratingKey(turn, c.id)]).length, 0);
  return {
    assigned: assigned > 0,
    submittedAt: submitted.includes(doctor.id)
      ? ((await selectOne(gateway, "submissions", { session_key: key, user_id: doctor.id }))?.submitted_at ?? null)
      : null,
    criteria,
    ratings,
    progress: { total, rated },
    otherSubmitted: submitted.filter((id) => id !== doctor.id).length,
  };
}

export interface RatingInput {
  turnIndex: number;
  criterionId: string;
  /** null clears the mark. */
  verdict: Verdict | null;
  comment: string;
}

export function parseRatingInput(body: Record<string, unknown>): RatingInput {
  const { turnIndex, criterionId, verdict, comment } = body;
  if (typeof turnIndex !== "number" || !Number.isInteger(turnIndex)) throw new ReviewError(400, "turnIndex is required.");
  if (typeof criterionId !== "string" || criterionId === "") throw new ReviewError(400, "criterionId is required.");
  if (verdict !== null && !VERDICTS.includes(verdict as Verdict)) {
    throw new ReviewError(400, "verdict must be met, not_met, na or null.");
  }
  const text = typeof comment === "string" ? comment.trim() : "";
  if (text.length > MAX_COMMENT_LENGTH) throw new ReviewError(400, `Comments are limited to ${MAX_COMMENT_LENGTH} characters.`);
  return { turnIndex, criterionId, verdict: verdict as Verdict | null, comment: text };
}

async function requireOpenReview(gateway: Gateway, doctor: Doctor, key: string): Promise<void> {
  await requireAssigned(gateway, key, doctor);
  if ((await submittedUserIds(gateway, key)).includes(doctor.id)) {
    throw new ReviewError(409, "You have already submitted this review.");
  }
}

export async function saveRating(gateway: Gateway, doctor: Doctor, key: string, input: RatingInput): Promise<void> {
  await requireOpenReview(gateway, doctor, key);
  const state = await getReviewState(gateway, doctor, key);
  const criterion = state.criteria[input.turnIndex]?.find((candidate) => candidate.id === input.criterionId);
  if (!criterion) throw new ReviewError(404, "That criterion did not apply to this message.");
  const where = { session_key: key, user_id: doctor.id, turn_index: input.turnIndex, criterion_id: input.criterionId };
  if (input.verdict === null) {
    await gateway.remove("turn_ratings", where);
    return;
  }
  const now = new Date().toISOString();
  const existing = await selectOne(gateway, "turn_ratings", where);
  const row: TurnRatingRow = {
    ...where,
    rater_id: doctor.raterId,
    side: criterion.side,
    weight: criterion.weight,
    verdict: input.verdict,
    comment: input.comment,
    created_at: existing?.created_at ?? now,
    updated_at: now,
  };
  await gateway.upsert("turn_ratings", row, ["session_key", "user_id", "turn_index", "criterion_id"]);
}

export async function submitReview(gateway: Gateway, doctor: Doctor, key: string): Promise<void> {
  await requireOpenReview(gateway, doctor, key);
  const { progress } = await getReviewState(gateway, doctor, key);
  if (progress.rated < progress.total) {
    throw new ReviewError(409, `${progress.total - progress.rated} criteria are still unmarked.`);
  }
  await gateway.insert("submissions", {
    session_key: key,
    user_id: doctor.id,
    rater_id: doctor.raterId,
    submitted_at: new Date().toISOString(),
  });
}

// --- criteria added by doctors --------------------------------------------------

function refuse(permission: Permission): void {
  if (!permission.ok) throw new ReviewError(permission.status, permission.reason);
}

export async function addCustomCriterion(
  gateway: Gateway,
  doctor: Doctor,
  key: string,
  body: Record<string, unknown>,
): Promise<CustomCriterionRow> {
  await requireAssigned(gateway, key, doctor);
  const parsed = validateCustomCriterionInput(body);
  if (!parsed.ok) throw new ReviewError(400, parsed.error);
  const view = await requireView(gateway, key, doctor);
  const turn = view.record.turns.find((candidate) => candidate.index === parsed.value.turnIndex);
  if (!turn) throw new ReviewError(404, "That message does not exist.");
  const [submitted, own] = await Promise.all([
    submittedUserIds(gateway, key),
    gateway.count("custom_criteria", { session_key: key, user_id: doctor.id }),
  ]);
  refuse(checkCanAdd({ submittedRaterCount: submitted.length, ownCriteriaCount: own }));
  const seq = await gateway.nextSequence(`custom:${key}`);
  const now = new Date().toISOString();
  const row: CustomCriterionRow = {
    id: customCriterionId(key, seq),
    session_key: key,
    seq,
    turn_index: turn.index,
    segment_id: turn.segment_id,
    side: sideOfTurn(turn),
    category: parsed.value.category,
    title: titleFromText(parsed.value.text),
    match_criteria: parsed.value.text,
    weight: parsed.value.weight,
    origin: ORIGIN_ADDED,
    user_id: doctor.id,
    rater_id: doctor.raterId,
    created_at: now,
    updated_at: now,
  };
  await gateway.insert("custom_criteria", row);
  return row;
}

async function requireOwnCustom(gateway: Gateway, doctor: Doctor, key: string, id: string): Promise<CustomCriterionRow> {
  const row = await selectOne(gateway, "custom_criteria", { id, session_key: key });
  if (!row) throw new ReviewError(404, "Criterion not found.");
  const [submitted, raters] = await Promise.all([submittedUserIds(gateway, key), raterCountsByCriterion(gateway, key)]);
  const reason = lockOf(row, doctor, raters, submitted);
  if (reason) throw new ReviewError(row.user_id === doctor.id ? 409 : 403, reason);
  return row;
}

export async function updateCustomCriterion(
  gateway: Gateway,
  doctor: Doctor,
  key: string,
  id: string,
  body: Record<string, unknown>,
): Promise<void> {
  const row = await requireOwnCustom(gateway, doctor, key, id);
  const parsed = validateCustomCriterionInput({ ...body, turnIndex: row.turn_index });
  if (!parsed.ok) throw new ReviewError(400, parsed.error);
  await gateway.update(
    "custom_criteria",
    { id },
    {
      title: titleFromText(parsed.value.text),
      match_criteria: parsed.value.text,
      weight: parsed.value.weight,
      category: parsed.value.category,
      updated_at: new Date().toISOString(),
    },
  );
}

export async function deleteCustomCriterion(gateway: Gateway, doctor: Doctor, key: string, id: string): Promise<void> {
  await requireOwnCustom(gateway, doctor, key, id);
  await gateway.remove("turn_ratings", { session_key: key, criterion_id: id });
  await gateway.remove("custom_criteria", { id });
}
