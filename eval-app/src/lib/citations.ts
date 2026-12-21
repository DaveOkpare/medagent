/**
 * Which chats point at which EMR records: a segment names the encounters it is
 * about (`linked_emr_event_indices`), and an assistant message lists the
 * documents it opened (`tool_calls[].documents`). Both feed the encounter page,
 * the patient map and the "cited by" chips.
 */
import { sessionKeyOf } from "./documents.ts";
import type { ConversationRecord } from "./types.ts";

export type CitedKind = "encounter" | "lab" | "imaging" | "medication";

export interface Citation {
  eventIndex: number;
  kind: CitedKind;
  /** Position inside the encounter's list; null for the encounter itself. */
  position: number | null;
  sessionKey: string;
  sessionId: string;
  segmentId: string;
  /** The message that opened the document; null when the segment is only linked to it. */
  turnIndex: number | null;
  how: "linked" | "opened";
}

const KINDS: CitedKind[] = ["encounter", "lab", "imaging", "medication"];

export function citationsOf(record: ConversationRecord): Citation[] {
  const key = sessionKeyOf(record.patient_id, record.session_id);
  const base = { sessionKey: key, sessionId: record.session_id };
  const out: Citation[] = [];
  for (const segment of record.segments) {
    for (const eventIndex of segment.linked_emr_event_indices ?? []) {
      out.push({ ...base, eventIndex, kind: "encounter", position: null, segmentId: segment.segment_id, turnIndex: null, how: "linked" });
    }
  }
  for (const turn of record.turns) {
    for (const call of turn.tool_calls ?? []) {
      for (const doc of call.documents ?? []) {
        if (!KINDS.includes(doc.kind as CitedKind)) continue;
        const [event, position] = doc.ref.split(":");
        const eventIndex = Number(event);
        if (Number.isNaN(eventIndex)) continue;
        out.push({
          ...base,
          eventIndex,
          kind: doc.kind as CitedKind,
          position: doc.kind === "encounter" ? null : Number(position ?? 0),
          segmentId: turn.segment_id,
          turnIndex: turn.index,
          how: "opened",
        });
      }
    }
  }
  return out;
}

/** Citations of one record (or of the whole encounter when `position` is omitted). */
export function citationsFor(citations: Citation[], eventIndex: number, kind: CitedKind, position?: number): Citation[] {
  return citations.filter(
    (citation) =>
      citation.eventIndex === eventIndex &&
      (kind === "encounter" ? true : citation.kind === kind && citation.position === (position ?? 0)),
  );
}

export interface CitingSession {
  sessionKey: string;
  sessionId: string;
  turns: number[];
}

/** The distinct chats among some citations, with the messages that opened a document. */
export function citingSessions(citations: Citation[]): CitingSession[] {
  const bySession = new Map<string, CitingSession>();
  for (const citation of citations) {
    const entry = bySession.get(citation.sessionKey) ?? { sessionKey: citation.sessionKey, sessionId: citation.sessionId, turns: [] };
    if (citation.turnIndex !== null && !entry.turns.includes(citation.turnIndex)) entry.turns.push(citation.turnIndex);
    bySession.set(citation.sessionKey, entry);
  }
  return [...bySession.values()].sort((a, b) => a.sessionKey.localeCompare(b.sessionKey));
}
