/**
 * Adding, rewording and removing the messages a doctor writes into a conversation. Each is stored as an
 * `added_turns` row tagged `clinician_added`, with who wrote it and why; the corpus record is never touched.
 * An added message belongs to its author until someone else builds on it (rates or annotates it, or writes
 * a message after it).
 */
import { randomUUID } from "node:crypto";
import {
  MAX_ADDED_TURNS_PER_RATER,
  addedTurnIndex,
  validateAddedText,
  validateAddedTurnInput,
} from "./added-turns.ts";
import { getConversation } from "./corpus.ts";
import { checkReason, mayEditConversation } from "./edit-service.ts";
import { ORIGIN_ADDED } from "./provenance.ts";
import { ReviewError } from "./review-error.ts";
import { selectOne, type Gateway } from "./store/gateway.ts";
import type { AddedTurnRow } from "./store/rows.ts";
import type { Doctor } from "./types.ts";

async function requireMayEdit(gateway: Gateway, doctor: Doctor, key: string): Promise<void> {
  if (!(await mayEditConversation(gateway, doctor, key))) {
    throw new ReviewError(403, "Only the raters assigned to this conversation can add messages to it.");
  }
}

/** Writes a new message after an existing one: { afterTurnIndex, role, content, reason }. */
export async function addTurn(gateway: Gateway, doctor: Doctor, key: string, body: Record<string, unknown>): Promise<AddedTurnRow> {
  await requireMayEdit(gateway, doctor, key);
  const parsed = validateAddedTurnInput(body);
  if (!parsed.ok) throw new ReviewError(400, parsed.error);
  const reason = checkReason(body.reason);
  const view = await getConversation(gateway, key, true);
  if (!view) throw new ReviewError(404, "Conversation not found.");
  const anchor = view.record.turns.find((turn) => turn.index === parsed.value.afterTurnIndex);
  if (!anchor) throw new ReviewError(404, "The message to add after does not exist.");
  if ((await gateway.count("added_turns", { session_key: key, user_id: doctor.id })) >= MAX_ADDED_TURNS_PER_RATER) {
    throw new ReviewError(409, `You can add up to ${MAX_ADDED_TURNS_PER_RATER} messages to one conversation.`);
  }
  const seq = await gateway.nextSequence(`added-turn:${key}`);
  const now = new Date().toISOString();
  const row: AddedTurnRow = {
    id: `ADDED-${key}-${seq}`,
    session_key: key,
    seq,
    turn_index: addedTurnIndex(seq),
    after_turn_index: anchor.index,
    segment_id: anchor.segment_id,
    role: parsed.value.role,
    content: parsed.value.content,
    reason,
    origin: ORIGIN_ADDED,
    user_id: doctor.id,
    rater_id: doctor.raterId,
    created_at: now,
    updated_at: now,
  };
  await gateway.insert("added_turns", row);
  return row;
}

async function requireOwned(gateway: Gateway, doctor: Doctor, key: string, turnIndex: number): Promise<AddedTurnRow> {
  const row = await selectOne(gateway, "added_turns", { session_key: key, turn_index: turnIndex });
  if (!row) throw new ReviewError(404, "That added message does not exist.");
  if (row.user_id !== doctor.id && !doctor.isAdmin) throw new ReviewError(403, "Only its author can change an added message.");
  return row;
}

async function othersHaveBuiltOnIt(gateway: Gateway, row: AddedTurnRow): Promise<boolean> {
  const [ratings, criteria, followers] = await Promise.all([
    gateway.select("turn_ratings", { session_key: row.session_key, turn_index: row.turn_index }, { columns: ["user_id"] }),
    gateway.select("custom_criteria", { session_key: row.session_key, turn_index: row.turn_index }, { columns: ["user_id"] }),
    gateway.count("added_turns", { session_key: row.session_key, after_turn_index: row.turn_index }),
  ]);
  const byOthers = [...ratings, ...criteria].some((other) => other.user_id !== row.user_id);
  return byOthers || followers > 0;
}

/** Rewords an added message while nobody else has built on it: { content, reason }. */
export async function updateAddedTurn(gateway: Gateway, doctor: Doctor, key: string, turnIndex: number, body: Record<string, unknown>): Promise<void> {
  const row = await requireOwned(gateway, doctor, key, turnIndex);
  const text = validateAddedText(body.content);
  if (!text.ok) throw new ReviewError(400, text.error);
  const reason = checkReason(body.reason);
  if (await othersHaveBuiltOnIt(gateway, row)) {
    throw new ReviewError(409, "Someone else has rated or followed this message, so it can no longer be reworded.");
  }
  await gateway.update("added_turns", { id: row.id }, { content: text.value, reason, updated_at: new Date().toISOString() });
}

/** Removes an added message and the author's own marks and criteria on it, while nobody else has built on it. */
export async function deleteAddedTurn(gateway: Gateway, doctor: Doctor, key: string, turnIndex: number): Promise<void> {
  const row = await requireOwned(gateway, doctor, key, turnIndex);
  if (await othersHaveBuiltOnIt(gateway, row)) {
    throw new ReviewError(409, "Someone else has rated or followed this message, so it can no longer be removed.");
  }
  const own = await gateway.select("custom_criteria", { session_key: key, turn_index: turnIndex }, { columns: ["id"] });
  for (const criterion of own) await gateway.remove("turn_ratings", { session_key: key, criterion_id: criterion.id });
  await gateway.remove("custom_criteria", { session_key: key, turn_index: turnIndex });
  await gateway.remove("turn_ratings", { session_key: key, turn_index: turnIndex });
  await gateway.remove("added_turns", { id: row.id });
}
