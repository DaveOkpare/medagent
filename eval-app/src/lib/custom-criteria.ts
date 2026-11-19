/**
 * Rules for criteria a clinician adds while reviewing a session: validation,
 * ids, the edit lock, and the shape the rest of the app sees. Pure -- the
 * database lives in criteria-repo.ts.
 *
 * A custom criterion belongs to the session, not to its author, so both
 * raters mark the same list. Weights use the corpus scale: positive is
 * desired behaviour, negative a penalty.
 */
import type { CustomCriterionInfo, SessionCriterion, Side } from "./types.ts";

export const MAX_CUSTOM_TEXT_LENGTH = 300;
export const MIN_CUSTOM_WEIGHT = -10;
export const MAX_CUSTOM_WEIGHT = 10;
export const MAX_CUSTOM_CRITERIA_PER_RATER = 25;
export const CUSTOM_ID_PREFIX = "CUSTOM-";
export const CUSTOM_CATEGORY = "clinician_added";
export const CUSTOM_TITLE = "Clinician-added criterion";

/** The side names the rubric files use, accepted by the API. */
export const API_SIDES = ["ai_agent", "user_agent"] as const;
export type ApiSide = (typeof API_SIDES)[number];

const SIDE_BY_API_SIDE: Record<ApiSide, Side> = { ai_agent: "assistant", user_agent: "patient" };
const API_SIDE_BY_SIDE: Record<Side, ApiSide> = { assistant: "ai_agent", patient: "user_agent" };

export function apiSideOf(side: Side): ApiSide {
  return API_SIDE_BY_SIDE[side];
}

export interface CustomCriterionInput {
  text: string;
  side: Side;
  weight: number;
  theme: string | null;
}

export type Validation<T> = { ok: true; value: T } | { ok: false; error: string };

function isApiSide(value: unknown): value is ApiSide {
  return typeof value === "string" && (API_SIDES as readonly string[]).includes(value);
}

function validateText(raw: unknown): Validation<string> {
  if (typeof raw !== "string") return { ok: false, error: "text is required." };
  const text = raw.trim();
  if (text === "") return { ok: false, error: "text is required." };
  if (text.length > MAX_CUSTOM_TEXT_LENGTH) {
    return { ok: false, error: `text is limited to ${MAX_CUSTOM_TEXT_LENGTH} characters.` };
  }
  return { ok: true, value: text };
}

function validateWeight(raw: unknown): Validation<number> {
  const inRange = typeof raw === "number" && raw >= MIN_CUSTOM_WEIGHT && raw <= MAX_CUSTOM_WEIGHT;
  if (!inRange || !Number.isInteger(raw) || raw === 0) {
    return { ok: false, error: `weight must be a whole number from ${MIN_CUSTOM_WEIGHT} to ${MAX_CUSTOM_WEIGHT}, not 0.` };
  }
  return { ok: true, value: raw };
}

function validateTheme(raw: unknown, sessionThemes: string[]): Validation<string | null> {
  if (raw === undefined || raw === null || raw === "") return { ok: true, value: null };
  if (typeof raw !== "string" || !sessionThemes.includes(raw)) {
    return { ok: false, error: "theme must be one of this session's themes." };
  }
  return { ok: true, value: raw };
}

/** Checks a request body; the first problem found is reported. */
export function validateCustomCriterionInput(
  body: Record<string, unknown>,
  sessionThemes: string[],
): Validation<CustomCriterionInput> {
  const text = validateText(body.text);
  if (!text.ok) return text;
  if (!isApiSide(body.side)) return { ok: false, error: `side must be ${API_SIDES.join(" or ")}.` };
  const weight = validateWeight(body.weight);
  if (!weight.ok) return weight;
  const theme = validateTheme(body.theme, sessionThemes);
  if (!theme.ok) return theme;
  return { ok: true, value: { text: text.value, side: SIDE_BY_API_SIDE[body.side], weight: weight.value, theme: theme.value } };
}

/** `CUSTOM-<session>-<n>`; the prefix keeps it clear of every corpus id. */
export function customCriterionId(sessionId: string, sequence: number): string {
  return `${CUSTOM_ID_PREFIX}${sessionId}-${sequence}`;
}

export function isCustomCriterionId(criterionId: string): boolean {
  return criterionId.startsWith(CUSTOM_ID_PREFIX);
}

export interface AddContext {
  /** Raters of the session who have already submitted. */
  submittedRaterCount: number;
  /** Criteria this rater has already added to the session. */
  ownCriteriaCount: number;
}

export type Permission = { ok: true } | { ok: false; status: number; reason: string };

/** Once any rater has submitted, the list is frozen: a later addition would
 * leave that rater's review incomplete and the two raters on different lists. */
export function checkCanAdd({ submittedRaterCount, ownCriteriaCount }: AddContext): Permission {
  if (submittedRaterCount > 0) {
    return { ok: false, status: 409, reason: "A rater has already submitted this session, so its criteria are fixed." };
  }
  if (ownCriteriaCount >= MAX_CUSTOM_CRITERIA_PER_RATER) {
    return { ok: false, status: 409, reason: `You can add at most ${MAX_CUSTOM_CRITERIA_PER_RATER} criteria to a session.` };
  }
  return { ok: true };
}

export interface ModifyContext {
  authorUserId: string;
  viewerUserId: string;
  /** Distinct raters other than the viewer who have rated the criterion. */
  otherRatersWhoRated: number;
  viewerHasSubmitted: boolean;
}

/** Only the author may edit or delete, and only while nobody else has rated it. */
export function checkCanModify(context: ModifyContext): Permission {
  if (context.authorUserId !== context.viewerUserId) {
    return { ok: false, status: 403, reason: "Only the rater who added this criterion can change it." };
  }
  if (context.viewerHasSubmitted) {
    return { ok: false, status: 409, reason: "You have already submitted this review." };
  }
  if (context.otherRatersWhoRated > 0) {
    return { ok: false, status: 409, reason: "Locked: another rater has already rated this criterion." };
  }
  return { ok: true };
}

export interface CustomCriterionRow {
  id: string;
  text: string;
  side: Side;
  weight: number;
  theme: string | null;
  userId: string;
  raterId: string;
  createdAt: string;
}

export type CriteriaViewer = { kind: "rater"; userId: string } | { kind: "admin" } | { kind: "none" };

export interface CustomCriterionState {
  otherRatersWhoRated: number;
  viewerHasSubmitted: boolean;
}

function infoFor(row: CustomCriterionRow, viewer: CriteriaViewer, state: CustomCriterionState): CustomCriterionInfo {
  const base = { createdAt: row.createdAt, authorRaterId: viewer.kind === "admin" ? row.raterId : null };
  if (viewer.kind !== "rater" || viewer.userId !== row.userId) {
    return { ...base, mine: false, editable: false, lockedReason: null };
  }
  const permission = checkCanModify({
    authorUserId: row.userId,
    viewerUserId: viewer.userId,
    ...state,
  });
  return { ...base, mine: true, editable: permission.ok, lockedReason: permission.ok ? null : permission.reason };
}

/** A stored custom criterion as the shared criterion type, so scoring,
 * grouping and comparison treat it like any other. */
export function toSessionCriterion(
  row: CustomCriterionRow,
  viewer: CriteriaViewer,
  state: CustomCriterionState,
): SessionCriterion {
  return {
    id: row.id,
    title: CUSTOM_TITLE,
    category: CUSTOM_CATEGORY,
    matchCriteria: row.text,
    weight: row.weight,
    side: row.side,
    source: "clinician",
    theme: row.theme,
    custom: infoFor(row, viewer, state),
  };
}

/** Corpus criteria first, then the clinician's additions in the order added. */
export function appendCustomCriteria(corpus: SessionCriterion[], custom: SessionCriterion[]): SessionCriterion[] {
  const taken = new Set(corpus.map((criterion) => criterion.id));
  return [...corpus, ...custom.filter((criterion) => !taken.has(criterion.id))];
}
