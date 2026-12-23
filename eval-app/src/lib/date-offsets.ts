/** Date offsets as the corpus writes them ("-8 months", "-1.4 years"), converted to days. */

/** The month and year lengths the corpus itself sorts by, so "-1.4 years" and "-17 months" order the same way here. */
const UNIT_DAYS: Record<string, number> = { day: 1, week: 7, month: 30, year: 365 };
const NOW_WORDS = new Set(["0", "now", "today", "current", "present"]);
const OFFSET_PATTERN = /^\s*([+-]?\d+(?:\.\d+)?)\s*(day|week|month|year)s?\s*$/i;

/**
 * Converts a stored date offset into signed days from today.
 *
 * Args:
 *   raw: The offset, e.g. "-8 years" or "today".
 *
 * Returns:
 *   Days relative to today (negative is the past), or `null` when unparseable.
 */
export function parseOffsetDays(raw: unknown): number | null {
  if (raw === null || raw === undefined) return null;
  const text = String(raw).trim().toLowerCase();
  if (NOW_WORDS.has(text)) return 0;
  const match = OFFSET_PATTERN.exec(text);
  if (!match) return null;
  return Math.round(Number.parseFloat(match[1]) * UNIT_DAYS[match[2].toLowerCase()] * 100) / 100;
}

/** A short axis label for a day count: "now", "-3 wk", "-8 mo", "-2.5 y". */
export function offsetLabel(days: number): string {
  const ago = Math.abs(days);
  if (ago < 1) return "now";
  if (ago < 30) return `-${Math.round(ago / 7) || 1} wk`;
  if (ago < 365) return `-${Math.round(ago / 30)} mo`;
  return `-${(ago / 365).toFixed(1).replace(/\.0$/, "")} y`;
}
