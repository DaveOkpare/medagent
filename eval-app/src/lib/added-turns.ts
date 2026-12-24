/**
 * Messages a doctor writes into a conversation. They are rows beside the record, never part of it:
 * `mergeAddedTurns` lays them over the corpus messages when a conversation is read, each after the
 * message it was written to follow. Pure -- the database lives in added-turn-service.ts.
 */
import type { AddedTurnRow } from "./store/rows.ts";
import type { Turn } from "./types.ts";

/** An added message's index is this plus its sequence number, far above any corpus message's. */
export const ADDED_TURN_INDEX_BASE = 10_000;
export const MAX_ADDED_TURN_LENGTH = 4000;
export const MAX_ADDED_TURNS_PER_RATER = 20;
export const ADDED_TURN_ROLES = ["user", "assistant"] as const;

export type AddedTurnRole = (typeof ADDED_TURN_ROLES)[number];

export const addedTurnIndex = (sequence: number): number => ADDED_TURN_INDEX_BASE + sequence;
export const isAddedTurnIndex = (turnIndex: number): boolean => turnIndex >= ADDED_TURN_INDEX_BASE;

export interface AddedTurnInput {
  afterTurnIndex: number;
  role: AddedTurnRole;
  content: string;
}

export type Checked<T> = { ok: true; value: T } | { ok: false; error: string };

export function validateAddedTurnInput(body: Record<string, unknown>): Checked<AddedTurnInput> {
  const { afterTurnIndex, role, content } = body;
  if (typeof afterTurnIndex !== "number" || !Number.isInteger(afterTurnIndex) || afterTurnIndex < 0) {
    return { ok: false, error: "afterTurnIndex must be the index of the message it follows." };
  }
  if (!ADDED_TURN_ROLES.includes(role as AddedTurnRole)) return { ok: false, error: "role must be user or assistant." };
  const text = validateAddedText(content);
  if (!text.ok) return text;
  return { ok: true, value: { afterTurnIndex, role: role as AddedTurnRole, content: text.value } };
}

export function validateAddedText(content: unknown): Checked<string> {
  const text = typeof content === "string" ? content.trim() : "";
  if (text === "") return { ok: false, error: "Write the message." };
  if (text.length > MAX_ADDED_TURN_LENGTH) return { ok: false, error: `A message is limited to ${MAX_ADDED_TURN_LENGTH} characters.` };
  return { ok: true, value: text };
}

/** How a message is named on screen: its number, or "the added message" for one a doctor wrote. */
export function turnLabel(turn: Pick<Turn, "index" | "added">): string {
  return turn.added ? "the added message" : `message ${turn.index + 1}`;
}

/** An added message as the transcript reads it: no judge, no attempts, and a mark saying who wrote it. */
export function turnFromAdded(row: AddedTurnRow): Turn {
  return {
    index: row.turn_index,
    role: row.role,
    segment_id: row.segment_id,
    content: row.content,
    score: null,
    accepted: true,
    rubric_verdicts: [],
    added: { id: row.id, authorRaterId: row.rater_id, at: row.created_at, updatedAt: row.updated_at, reason: row.reason, origin: row.origin },
  };
}

/**
 * The corpus messages with the added ones in place, each after the message it follows and, for several
 * after the same one, in the order they were added. An added message whose anchor is gone goes last.
 */
export function mergeAddedTurns(turns: Turn[], rows: AddedTurnRow[]): Turn[] {
  if (rows.length === 0) return turns;
  const bySeq = [...rows].sort((a, b) => a.seq - b.seq);
  const after = new Map<number, AddedTurnRow[]>();
  const known = new Set<number>([...turns.map((t) => t.index), ...rows.map((r) => r.turn_index)]);
  for (const row of bySeq) {
    const anchor = known.has(row.after_turn_index) ? row.after_turn_index : -1;
    after.set(anchor, [...(after.get(anchor) ?? []), row]);
  }
  const out: Turn[] = [];
  const place = (anchor: number) => {
    for (const row of after.get(anchor) ?? []) {
      out.push(turnFromAdded(row));
      place(row.turn_index);
    }
  };
  for (const turn of turns) {
    out.push(turn);
    place(turn.index);
  }
  place(-1);
  return out;
}
