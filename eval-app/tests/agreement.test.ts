import assert from "node:assert/strict";
import { test } from "node:test";
import {
  cohensKappa,
  emptyTable,
  isDisagreement,
  pooledAgreement,
  sessionAgreement,
  type VerdictPair,
} from "../src/lib/agreement.ts";

function pairs(spec: string): VerdictPair[] {
  const code = { m: "met", n: "not_met", x: "na" } as const;
  return spec.split(" ").map((p) => ({ a: code[p[0] as keyof typeof code], b: code[p[1] as keyof typeof code] }));
}

test("percent agreement is over criteria both raters marked applicable", () => {
  // 3 shared applicable (mm, nn, mn) -> 2 agree; xm and xx are excluded.
  const result = sessionAgreement(pairs("mm nn mn xm xx"));
  assert.equal(result.n, 3);
  assert.equal(result.agreed, 2);
  assert.ok(Math.abs((result.percentAgreement ?? 0) - 2 / 3) < 1e-12);
});

test("one rater marking na is an applicability disagreement, not a verdict disagreement", () => {
  const result = sessionAgreement(pairs("mm xm mx xx"));
  assert.equal(result.applicabilityDisagreements, 2);
  assert.equal(result.n, 1);
  assert.equal(isDisagreement("na", "met"), true);
  assert.equal(isDisagreement("met", "met"), false);
  assert.equal(isDisagreement(null, "met"), false);
});

test("kappa matches a hand-computed 2x2 table", () => {
  // 20 met/met, 5 met/not, 10 not/met, 15 not/not, n=50
  // po=0.7, pA(met)=0.5, pB(met)=0.6, pe=0.5*0.6+0.5*0.4=0.5, kappa=0.4
  const kappa = cohensKappa({ bothMet: 20, aMetBNotMet: 5, aNotMetBMet: 10, bothNotMet: 15 });
  assert.ok(kappa !== null && Math.abs(kappa - 0.4) < 1e-12);
});

test("kappa is 1 for perfect agreement with both verdicts used", () => {
  assert.equal(cohensKappa({ bothMet: 3, aMetBNotMet: 0, aNotMetBMet: 0, bothNotMet: 2 }), 1);
});

test("kappa is negative when raters systematically disagree", () => {
  const kappa = cohensKappa({ bothMet: 0, aMetBNotMet: 3, aNotMetBMet: 3, bothNotMet: 0 });
  assert.equal(kappa, -1);
});

test("kappa is null when not computable", () => {
  assert.equal(cohensKappa(emptyTable()), null);
  // Both raters said met throughout: chance agreement is 1, kappa undefined.
  assert.equal(cohensKappa({ bothMet: 8, aMetBNotMet: 0, aNotMetBMet: 0, bothNotMet: 0 }), null);
  assert.equal(sessionAgreement(pairs("xx xm")).kappa, null);
  assert.equal(sessionAgreement(pairs("xx xm")).percentAgreement, null);
});

test("pooled agreement sums the 2x2 tables rather than averaging percentages", () => {
  const small = sessionAgreement(pairs("mm")); // 1 of 1 agree
  const large = sessionAgreement(pairs("mn mn nm nm mm nn nn nn")); // 4 of 8 agree
  const pooled = pooledAgreement([small, large]);
  assert.equal(pooled.n, 9);
  assert.equal(pooled.agreed, 5);
  assert.ok(Math.abs((pooled.percentAgreement ?? 0) - 5 / 9) < 1e-12);
});

test("pooled agreement of nothing is n/a", () => {
  const pooled = pooledAgreement([]);
  assert.equal(pooled.n, 0);
  assert.equal(pooled.percentAgreement, null);
  assert.equal(pooled.kappa, null);
});
