/**
 * Rules for saving an edited transcript: the shape a turn must have, and when
 * the transcript is closed to edits. Pure -- the route reads the counts.
 *
 * Ratings are made against the transcript as it stood, so once every assigned
 * rater has submitted, a further edit would change what they scored.
 */
import type { ChatTurn, Role } from "./types.ts";

export const MAX_TURNS_PER_SESSION = 400;
export const MAX_TURN_TEXT_LENGTH = 20_000;
const ROLES: readonly Role[] = ["user", "assistant"];
/** The workspace numbers turns from 1 and renumbers after every edit. */
const FIRST_TURN_INDEX = 1;

export type TranscriptValidation = { ok: true; turns: ChatTurn[] } | { ok: false; error: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isText(value: unknown): value is string | null {
  return value === null || (typeof value === "string" && value.length <= MAX_TURN_TEXT_LENGTH);
}

function problemWithTurn(turn: unknown, position: number): string | null {
  const label = `Turn ${position + 1}`;
  if (!isRecord(turn)) return `${label} must be an object.`;
  if (typeof turn.id !== "string" || turn.id === "") return `${label} needs an id.`;
  if (!ROLES.includes(turn.role as Role)) return `${label} must have role user or assistant.`;
  const expectedIndex = position + FIRST_TURN_INDEX;
  if (turn.turnIndex !== expectedIndex) return `${label} must have turnIndex ${expectedIndex}.`;
  if (!isText(turn.content) || !isText(turn.thought ?? null)) {
    return `${label} text must be a string of at most ${MAX_TURN_TEXT_LENGTH} characters.`;
  }
  if (!Array.isArray(turn.toolCalls) || !Array.isArray(turn.toolResults)) {
    return `${label} needs toolCalls and toolResults lists.`;
  }
  return null;
}

/** Checks an edited transcript; the first problem found is reported. */
export function validateTurns(value: unknown): TranscriptValidation {
  if (!Array.isArray(value)) return { ok: false, error: "turns must be a list." };
  if (value.length === 0) return { ok: false, error: "A transcript needs at least one turn." };
  if (value.length > MAX_TURNS_PER_SESSION) {
    return { ok: false, error: `A transcript is limited to ${MAX_TURNS_PER_SESSION} turns.` };
  }
  for (const [position, turn] of value.entries()) {
    const problem = problemWithTurn(turn, position);
    if (problem !== null) return { ok: false, error: problem };
  }
  const ids = new Set(value.map((turn: ChatTurn) => turn.id));
  if (ids.size !== value.length) return { ok: false, error: "Turn ids must be unique." };
  return { ok: true, turns: value as ChatTurn[] };
}

/** Whether the transcript is closed: every assigned rater has submitted. */
export function transcriptIsClosed(counts: { assignedRaters: number; submittedRaters: number }): boolean {
  return counts.assignedRaters > 0 && counts.submittedRaters >= counts.assignedRaters;
}
