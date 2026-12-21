/** Who has done what: corrections, validation marks, ratings and submitted reviews per rater. */
import type { Gateway } from "./store/gateway.ts";

export interface Contributor {
  raterId: string;
  fullName: string;
  role: string;
  edits: number;
  validations: number;
  ratings: number;
  submissions: number;
}

export function totalContributions(contributor: Contributor): number {
  return contributor.edits + contributor.validations + contributor.ratings + contributor.submissions;
}

function countBy(rows: { user_id: string }[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const row of rows) counts.set(row.user_id, (counts.get(row.user_id) ?? 0) + 1);
  return counts;
}

/** Contributors with at least one action, most active first. */
export async function listContributors(gateway: Gateway): Promise<Contributor[]> {
  const [profiles, edits, validations, ratings, submissions] = await Promise.all([
    gateway.select("profiles"),
    gateway.select("record_edits", {}, { columns: ["user_id"] }),
    gateway.select("validations", {}, { columns: ["user_id"] }),
    gateway.select("turn_ratings", {}, { columns: ["user_id"] }),
    gateway.select("submissions", {}, { columns: ["user_id"] }),
  ]);
  const tallies = { edits: countBy(edits), validations: countBy(validations), ratings: countBy(ratings), submissions: countBy(submissions) };
  return profiles
    .map((p): Contributor => ({
      raterId: p.rater_id,
      fullName: p.full_name,
      role: p.role,
      edits: tallies.edits.get(p.id) ?? 0,
      validations: tallies.validations.get(p.id) ?? 0,
      ratings: tallies.ratings.get(p.id) ?? 0,
      submissions: tallies.submissions.get(p.id) ?? 0,
    }))
    .filter((c) => totalContributions(c) > 0)
    .sort((a, b) => totalContributions(b) - totalContributions(a) || a.raterId.localeCompare(b.raterId));
}
