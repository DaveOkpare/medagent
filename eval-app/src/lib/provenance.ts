/**
 * How a row came to exist. Everything a doctor writes is stored beside the corpus, never over it, and
 * carries one of these tags so a consumer of the database can tell corpus material from clinician material
 * without joining anything.
 *
 * - `clinician_edit`: a correction of something already in the corpus. The row links to the original
 *   (`entity_type` + `entity_key`) and keeps the value before and after.
 * - `clinician_added`: something new, with no original (a criterion, a message).
 */
export const ORIGIN_EDIT = "clinician_edit";
export const ORIGIN_ADDED = "clinician_added";

export type Origin = typeof ORIGIN_EDIT | typeof ORIGIN_ADDED;
