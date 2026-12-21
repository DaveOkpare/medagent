/**
 * Rules for criteria a clinician adds to a message while reviewing: validation,
 * ids and the edit lock. Pure -- the database lives in review-service.ts.
 *
 * A custom criterion belongs to the session, not to its author, so both raters
 * of the session mark the same list. Weights use the corpus scale: positive is
 * desired behaviour, negative a penalty.
 */
export const MAX_CUSTOM_TEXT_LENGTH = 300;
export const MAX_CUSTOM_TITLE_LENGTH = 80;
export const MIN_CUSTOM_WEIGHT = -10;
export const MAX_CUSTOM_WEIGHT = 10;
export const MAX_CUSTOM_CRITERIA_PER_RATER = 25;
export const CUSTOM_ID_PREFIX = "CUSTOM-";
export const CUSTOM_CATEGORY = "clinician_added";
const MAX_CATEGORY_LENGTH = 40;

export interface CustomCriterionInput {
  turnIndex: number;
  text: string;
  weight: number;
  category: string;
}

export type Validation<T> = { ok: true; value: T } | { ok: false; error: string };

function validateText(raw: unknown): Validation<string> {
  if (typeof raw !== "string" || raw.trim() === "") return { ok: false, error: "Describe the criterion." };
  const text = raw.trim();
  if (text.length > MAX_CUSTOM_TEXT_LENGTH) {
    return { ok: false, error: `The criterion is limited to ${MAX_CUSTOM_TEXT_LENGTH} characters.` };
  }
  return { ok: true, value: text };
}

function validateWeight(raw: unknown): Validation<number> {
  const inRange = typeof raw === "number" && raw >= MIN_CUSTOM_WEIGHT && raw <= MAX_CUSTOM_WEIGHT;
  if (!inRange || !Number.isInteger(raw) || raw === 0) {
    return { ok: false, error: `Weight must be a whole number from ${MIN_CUSTOM_WEIGHT} to ${MAX_CUSTOM_WEIGHT}, not 0.` };
  }
  return { ok: true, value: raw };
}

function validateCategory(raw: unknown): Validation<string> {
  if (raw === undefined || raw === null || raw === "") return { ok: true, value: CUSTOM_CATEGORY };
  if (typeof raw !== "string" || raw.length > MAX_CATEGORY_LENGTH || !/^[a-z_]+$/.test(raw)) {
    return { ok: false, error: "Category must be lowercase letters and underscores." };
  }
  return { ok: true, value: raw };
}

/** The shortest readable title for a free-text criterion. */
export function titleFromText(text: string): string {
  const firstLine = text.split("\n")[0];
  return firstLine.length <= MAX_CUSTOM_TITLE_LENGTH ? firstLine : `${firstLine.slice(0, MAX_CUSTOM_TITLE_LENGTH - 1).trimEnd()}…`;
}

export function validateCustomCriterionInput(body: Record<string, unknown>): Validation<CustomCriterionInput> {
  const turnIndex = body.turnIndex;
  if (typeof turnIndex !== "number" || !Number.isInteger(turnIndex) || turnIndex < 0) {
    return { ok: false, error: "turnIndex must be a message index." };
  }
  const text = validateText(body.text);
  if (!text.ok) return text;
  const weight = validateWeight(body.weight);
  if (!weight.ok) return weight;
  const category = validateCategory(body.category);
  if (!category.ok) return category;
  return { ok: true, value: { turnIndex, text: text.value, weight: weight.value, category: category.value } };
}

/** `CUSTOM-<session key>-<n>`; the prefix keeps it clear of every corpus id. */
export function customCriterionId(sessionKey: string, sequence: number): string {
  return `${CUSTOM_ID_PREFIX}${sessionKey}-${sequence}`;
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
