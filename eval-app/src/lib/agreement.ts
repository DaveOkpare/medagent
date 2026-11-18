/**
 * Inter-rater agreement between the two raters of a session.
 *
 * Percent agreement is computed over the criteria both raters marked
 * applicable (met or not met); a criterion either rater marked "na" is left
 * out of the percentage but still counted as an applicability disagreement
 * when only one of them did so. Cohen's kappa uses the same met / not-met
 * 2x2 table and is null when it is not computable (no shared applicable
 * criteria, or chance agreement is already 1, e.g. both raters used a single
 * verdict throughout).
 *
 * Pooled agreement sums the 2x2 tables of every double-rated session (micro
 * average), so a session with more shared criteria weighs more.
 */
import type { Verdict } from "./types.ts";

export interface VerdictPair {
  a: Verdict | null;
  b: Verdict | null;
}

/** Counts of (rater A, rater B) verdicts over criteria both marked applicable. */
export interface AgreementTable {
  bothMet: number;
  aMetBNotMet: number;
  aNotMetBMet: number;
  bothNotMet: number;
}

export interface AgreementResult {
  /** Criteria both raters marked applicable. */
  n: number;
  agreed: number;
  /** In [0, 1]; null when n is 0. */
  percentAgreement: number | null;
  /** In [-1, 1]; null when not computable. */
  kappa: number | null;
  /** Criteria where exactly one rater marked "na". */
  applicabilityDisagreements: number;
  table: AgreementTable;
}

const KAPPA_EPSILON = 1e-12;

export function emptyTable(): AgreementTable {
  return { bothMet: 0, aMetBNotMet: 0, aNotMetBMet: 0, bothNotMet: 0 };
}

/** True when both raters gave a verdict and the verdicts differ. */
export function isDisagreement(a: Verdict | null, b: Verdict | null): boolean {
  return a !== null && b !== null && a !== b;
}

function isApplicable(verdict: Verdict | null): verdict is "met" | "not_met" {
  return verdict === "met" || verdict === "not_met";
}

export function tableFromPairs(pairs: VerdictPair[]): AgreementTable {
  const table = emptyTable();
  for (const { a, b } of pairs) {
    if (!isApplicable(a) || !isApplicable(b)) continue;
    if (a === "met" && b === "met") table.bothMet += 1;
    else if (a === "met") table.aMetBNotMet += 1;
    else if (b === "met") table.aNotMetBMet += 1;
    else table.bothNotMet += 1;
  }
  return table;
}

export function addTables(left: AgreementTable, right: AgreementTable): AgreementTable {
  return {
    bothMet: left.bothMet + right.bothMet,
    aMetBNotMet: left.aMetBNotMet + right.aMetBNotMet,
    aNotMetBMet: left.aNotMetBMet + right.aNotMetBMet,
    bothNotMet: left.bothNotMet + right.bothNotMet,
  };
}

export function cohensKappa(table: AgreementTable): number | null {
  const n = table.bothMet + table.aMetBNotMet + table.aNotMetBMet + table.bothNotMet;
  if (n === 0) return null;
  const observed = (table.bothMet + table.bothNotMet) / n;
  const aMet = (table.bothMet + table.aMetBNotMet) / n;
  const bMet = (table.bothMet + table.aNotMetBMet) / n;
  const chance = aMet * bMet + (1 - aMet) * (1 - bMet);
  if (1 - chance < KAPPA_EPSILON) return null;
  return (observed - chance) / (1 - chance);
}

export function resultFromTable(table: AgreementTable, applicabilityDisagreements: number): AgreementResult {
  const n = table.bothMet + table.aMetBNotMet + table.aNotMetBMet + table.bothNotMet;
  const agreed = table.bothMet + table.bothNotMet;
  return {
    n,
    agreed,
    percentAgreement: n === 0 ? null : agreed / n,
    kappa: cohensKappa(table),
    applicabilityDisagreements,
    table,
  };
}

export function sessionAgreement(pairs: VerdictPair[]): AgreementResult {
  const applicabilityDisagreements = pairs.filter(
    ({ a, b }) => a !== null && b !== null && isApplicable(a) !== isApplicable(b),
  ).length;
  return resultFromTable(tableFromPairs(pairs), applicabilityDisagreements);
}

export function pooledAgreement(results: AgreementResult[]): AgreementResult {
  const table = results.reduce((sum, r) => addTables(sum, r.table), emptyTable());
  const applicabilityDisagreements = results.reduce((sum, r) => sum + r.applicabilityDisagreements, 0);
  return resultFromTable(table, applicabilityDisagreements);
}

/** "82%" or "n/a". */
export function formatPercent(value: number | null): string {
  return value === null ? "n/a" : `${(value * 100).toFixed(1)}%`;
}

/** "0.62" or "n/a". */
export function formatKappa(value: number | null): string {
  return value === null ? "n/a" : value.toFixed(2);
}
