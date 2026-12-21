/** Small display helpers shared by server and client components. */

const DAYS_PER_MONTH = 30;
const DAYS_PER_YEAR = 365;
const DAYS_PER_WEEK = 7;

/** "13 months ago", "3 weeks ago", "today" -- the corpus dates records by offset from the present. */
export function agoLabel(offsetDays: number | null | undefined): string {
  if (offsetDays === null || offsetDays === undefined) return "undated";
  const days = Math.abs(Math.round(offsetDays));
  const suffix = offsetDays > 0 ? "from now" : "ago";
  if (days === 0) return "today";
  const plural = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"} ${suffix}`;
  if (days >= DAYS_PER_YEAR) {
    const years = days / DAYS_PER_YEAR;
    return plural(Math.round(years * 10) / 10, "year");
  }
  if (days >= 2 * DAYS_PER_MONTH) return plural(Math.round(days / DAYS_PER_MONTH), "month");
  if (days >= 2 * DAYS_PER_WEEK) return plural(Math.round(days / DAYS_PER_WEEK), "week");
  return plural(days, "day");
}

export function percentOf(part: number, whole: number): number {
  return whole === 0 ? 0 : Math.round((part / whole) * 100);
}

export function initialsOf(name: string): string {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("");
}

export type Tone = "neutral" | "ok" | "warn" | "danger" | "accent" | "user" | "ai" | "tool";

export function severityTone(severity: string | null | undefined): Tone {
  const text = (severity ?? "").toLowerCase();
  if (text.includes("life")) return "danger";
  if (text.includes("severe")) return "warn";
  if (text.includes("moderate")) return "accent";
  return "neutral";
}

/** "emr_grounding" -> "EMR grounding". */
export function categoryLabel(category: string): string {
  const spaced = category.replace(/_/g, " ");
  return (spaced.charAt(0).toUpperCase() + spaced.slice(1)).replace(/\bemr\b/i, "EMR");
}

export function formatOutcome(outcome: string | undefined): string {
  return (outcome ?? "").toLowerCase().replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

export function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}
