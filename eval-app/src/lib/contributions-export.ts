/**
 * Everything doctors created or corrected, one row each, tagged with its origin. This is the file a
 * consumer of the data reads to tell clinician material from corpus material: an edit names the original
 * it corrects, an added message or criterion names where it was put.
 */
import type { Gateway } from "./store/gateway.ts";

export interface ContributionRow {
  kind: "message" | "criterion" | "edit";
  /** `clinician_added` for something new, `clinician_edit` for a correction of an original. */
  origin: string;
  /** The patient or conversation it belongs to. */
  scope: string;
  /** The id of the new thing, or of the original an edit corrects (`entity_type:entity_key`). */
  entity_key: string;
  /** For something new, the message it follows or sits on. */
  anchor: string;
  field: string;
  /** The value before the edit; empty for something new. */
  original: string;
  value: string;
  detail: string;
  reason: string;
  rater_id: string;
  created_at: string;
}

export const CONTRIBUTION_COLUMNS: (keyof ContributionRow)[] = [
  "kind", "origin", "scope", "entity_key", "anchor", "field", "original", "value", "detail", "reason", "rater_id", "created_at",
];

const asText = (value: unknown): string => (typeof value === "string" ? value : JSON.stringify(value));

export async function exportContributionRows(gateway: Gateway): Promise<ContributionRow[]> {
  const [edits, criteria, turns] = await Promise.all([
    gateway.select("record_edits"),
    gateway.select("custom_criteria"),
    gateway.select("added_turns"),
  ]);
  const rows: ContributionRow[] = [
    ...edits.map((e): ContributionRow => ({
      kind: "edit", origin: e.origin, scope: e.scope, entity_key: `${e.entity_type}:${e.entity_key}`, anchor: "",
      field: e.field, original: asText(e.original), value: asText(e.edited), detail: "", reason: e.reason,
      rater_id: e.rater_id, created_at: e.created_at,
    })),
    ...criteria.map((c): ContributionRow => ({
      kind: "criterion", origin: c.origin, scope: c.session_key, entity_key: c.id, anchor: `${c.session_key}#${c.turn_index}`,
      field: "match_criteria", original: "", value: c.match_criteria, detail: `weight ${c.weight} · ${c.category} · ${c.side}`,
      reason: "", rater_id: c.rater_id, created_at: c.created_at,
    })),
    ...turns.map((t): ContributionRow => ({
      kind: "message", origin: t.origin, scope: t.session_key, entity_key: t.id, anchor: `${t.session_key}#${t.after_turn_index}`,
      field: "content", original: "", value: t.content, detail: t.role, reason: t.reason,
      rater_id: t.rater_id, created_at: t.created_at,
    })),
  ];
  return rows.sort((a, b) => a.created_at.localeCompare(b.created_at) || a.entity_key.localeCompare(b.entity_key));
}
