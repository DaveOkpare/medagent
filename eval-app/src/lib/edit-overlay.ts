/**
 * Doctors' edits never overwrite a record. Each edit is a row beside the
 * original (who, when, why, the value before and after); the value a screen
 * shows is the original with the latest edit of each field laid over it.
 * Fields are addressed by a dotted path into the JSON ("lab_results.2.metrics.1.observed_value").
 */
import type { RecordEditRow } from "./store/rows.ts";

export type Path = (string | number)[];

export function parsePath(path: string): Path {
  return path.split(".").map((part) => (/^\d+$/.test(part) ? Number(part) : part));
}

export function joinPath(parts: Path): string {
  return parts.join(".");
}

export function getAtPath(target: unknown, path: string): unknown {
  let node: unknown = target;
  for (const part of parsePath(path)) {
    if (node === null || typeof node !== "object") return undefined;
    node = (node as Record<string | number, unknown>)[part];
  }
  return node;
}

function cloneContainer(node: unknown, nextKey: string | number): unknown {
  if (Array.isArray(node)) return [...node];
  if (node !== null && typeof node === "object") return { ...(node as object) };
  return typeof nextKey === "number" ? [] : {};
}

/** A copy of `target` with `value` at `path`; everything off the path is shared, not cloned. */
export function setAtPath<T>(target: T, path: string, value: unknown): T {
  const parts = parsePath(path);
  const write = (node: unknown, depth: number): unknown => {
    if (depth === parts.length) return value;
    const key = parts[depth];
    const copy = cloneContainer(node, key) as Record<string | number, unknown>;
    copy[key] = write(copy[key], depth + 1);
    return copy;
  };
  return write(target, 0) as T;
}

export function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** The newest edit of each field, in the order the fields were first edited. */
export function latestEditsByField(edits: RecordEditRow[]): Map<string, RecordEditRow> {
  const ordered = [...edits].sort((a, b) => a.created_at.localeCompare(b.created_at) || a.id.localeCompare(b.id));
  const latest = new Map<string, RecordEditRow>();
  for (const edit of ordered) latest.set(edit.field, edit);
  return latest;
}

export function applyEdits<T>(base: T, edits: RecordEditRow[]): T {
  let result = base;
  for (const edit of latestEditsByField(edits).values()) result = setAtPath(result, edit.field, edit.edited);
  return result;
}

/** What a screen needs to flag one edited value. */
export interface FieldEdit {
  field: string;
  original: unknown;
  current: unknown;
  /** True while the latest edit differs from the original (a restore clears it). */
  changed: boolean;
  by: string;
  at: string;
  reason: string;
  revisions: number;
}

export function fieldEdits(edits: RecordEditRow[]): Record<string, FieldEdit> {
  const counts = new Map<string, number>();
  for (const edit of edits) counts.set(edit.field, (counts.get(edit.field) ?? 0) + 1);
  const out: Record<string, FieldEdit> = {};
  for (const [field, edit] of latestEditsByField(edits)) {
    out[field] = {
      field,
      original: edit.original,
      current: edit.edited,
      changed: !sameValue(edit.original, edit.edited),
      by: edit.rater_id,
      at: edit.created_at,
      reason: edit.reason,
      revisions: counts.get(field) ?? 1,
    };
  }
  return out;
}

export function countChangedFields(edits: RecordEditRow[]): number {
  return Object.values(fieldEdits(edits)).filter((edit) => edit.changed).length;
}
