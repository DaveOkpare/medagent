/**
 * Builds the criteria list that applies to one session from the rubric
 * libraries synced into src/data/ (see scripts/sync-rubrics.mjs): the generic
 * list for each side plus, for each of the session's discussion types, that
 * theme's list for the same side. Pure -- rubrics-data.ts supplies the JSON.
 */
import type { Side, SessionCriterion } from "./types.ts";

export interface RawCriterion {
  id: string;
  title: string;
  category: string;
  match_criteria: string;
  weight: number;
}

export interface RubricLibrary {
  genericAssistant: RawCriterion[];
  genericPatient: RawCriterion[];
  /** Keyed by discussion type, as in theme_based_rubrics.json. */
  themes: Record<string, { ai_agent: RawCriterion[]; user_agent: RawCriterion[] }>;
}

export const SIDES: Side[] = ["assistant", "patient"];

export const SIDE_LABEL: Record<Side, string> = {
  assistant: "AI assistant",
  patient: "Simulated patient",
};

function toCriterion(
  raw: RawCriterion,
  side: Side,
  source: SessionCriterion["source"],
  theme: string | null,
): SessionCriterion {
  return {
    id: raw.id,
    title: raw.title,
    category: raw.category,
    matchCriteria: raw.match_criteria,
    weight: raw.weight,
    side,
    source,
    theme,
  };
}

function criteriaForSide(library: RubricLibrary, side: Side, themes: string[]): SessionCriterion[] {
  const generic = side === "assistant" ? library.genericAssistant : library.genericPatient;
  const result = generic.map((raw) => toCriterion(raw, side, "generic", null));
  for (const theme of themes) {
    const lists = library.themes[theme];
    if (!lists) continue;
    const raws = side === "assistant" ? lists.ai_agent : lists.user_agent;
    result.push(...raws.map((raw) => toCriterion(raw, side, "theme", theme)));
  }
  return result;
}

/** Assistant criteria first, then patient; a criterion id appears once. */
export function buildSessionCriteria(library: RubricLibrary, themes: string[]): SessionCriterion[] {
  const seen = new Set<string>();
  const result: SessionCriterion[] = [];
  for (const side of SIDES) {
    for (const criterion of criteriaForSide(library, side, themes)) {
      if (seen.has(criterion.id)) continue;
      seen.add(criterion.id);
      result.push(criterion);
    }
  }
  return result;
}

export interface CategoryGroup {
  category: string;
  criteria: SessionCriterion[];
}

export interface SideGroup {
  side: Side;
  categories: CategoryGroup[];
}

/** Groups by side, then category; categories keep first-seen order. */
export function groupBySideAndCategory(criteria: SessionCriterion[]): SideGroup[] {
  return SIDES.map((side) => {
    const byCategory = new Map<string, SessionCriterion[]>();
    for (const criterion of criteria) {
      if (criterion.side !== side) continue;
      byCategory.set(criterion.category, [...(byCategory.get(criterion.category) ?? []), criterion]);
    }
    const categories = [...byCategory].map(([category, items]) => ({ category, criteria: items }));
    return { side, categories };
  }).filter((group) => group.categories.length > 0);
}

/** "clinical_reasoning" -> "Clinical reasoning". */
export function formatCategory(category: string): string {
  const spaced = category.replace(/_/g, " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}
