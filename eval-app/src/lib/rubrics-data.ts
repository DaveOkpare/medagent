/**
 * The synced rubric libraries (see scripts/sync-rubrics.mjs) wired into
 * rubrics.ts. Server-side only: the client receives the per-session criteria
 * list as props instead of bundling ~160 KB of JSON.
 */
import genericAssistant from "../data/general_rubrics_ai_agent.json";
import genericPatient from "../data/general_rubrics_user_agent.json";
import themes from "../data/theme_based_rubrics.json";
import { buildSessionCriteria, type RubricLibrary } from "./rubrics.ts";
import type { SessionCriterion } from "./types.ts";

const LIBRARY = { genericAssistant, genericPatient, themes } as RubricLibrary;

export function criteriaForThemes(themeNames: string[]): SessionCriterion[] {
  return buildSessionCriteria(LIBRARY, themeNames);
}
