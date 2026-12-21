/** Where a document an assistant opened (`tool_calls[].documents`) lives in the app. */
import type { ToolDocument } from "./types.ts";

export interface DocumentRef {
  href: string | null;
  kind: string;
  label: string;
}

export function encounterPath(patientId: string, eventIndex: number | string): string {
  return `/patients/${patientId}/encounters/${eventIndex}`;
}

/** Anchor ids used on the encounter page, so a link lands on the exact lab, study or drug. */
export function itemAnchor(kind: "lab" | "imaging" | "medication", position: number | string): string {
  return `${kind === "medication" ? "rx" : kind}-${position}`;
}

export interface LinkContext {
  patientId: string;
  /** `PT.._S-..` keys of the conversations that exist, so a past-session link is never dead. */
  knownSessionKeys: ReadonlySet<string>;
}

export function sessionKeyOf(patientId: string, sessionId: string): string {
  return `${patientId}_${sessionId}`;
}

export function resolveDocument(doc: ToolDocument, context: LinkContext): DocumentRef {
  const { patientId } = context;
  const [event, position] = doc.ref.split(":");
  let href: string | null = null;
  if (doc.kind === "encounter") href = encounterPath(patientId, event);
  else if (doc.kind === "lab" || doc.kind === "imaging" || doc.kind === "medication") {
    href = `${encounterPath(patientId, event)}#${itemAnchor(doc.kind, position ?? "0")}`;
  } else if (doc.kind === "profile") href = `/patients/${patientId}`;
  else if (doc.kind === "session") {
    href = context.knownSessionKeys.has(sessionKeyOf(patientId, doc.ref)) ? `/chats/${sessionKeyOf(patientId, doc.ref)}` : null;
  }
  return { href, kind: doc.kind, label: doc.label };
}
