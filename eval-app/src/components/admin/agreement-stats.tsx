import { formatKappa, formatPercent, type AgreementResult } from "@/lib/agreement";

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-border bg-surface px-4 py-3">
      <p className="label">{label}</p>
      <p className="mt-0.5 text-xl font-semibold text-ink">{value}</p>
      {hint && <p className="text-xs text-ink-faint">{hint}</p>}
    </div>
  );
}

/** Percent agreement, Cohen's kappa and the counts behind them. */
export function AgreementStats({ result }: { result: AgreementResult }) {
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
      <Stat
        label="% agreement"
        value={formatPercent(result.percentAgreement)}
        hint={`${result.agreed} of ${result.n} criteria both marked applicable`}
      />
      <Stat label="Cohen's kappa" value={formatKappa(result.kappa)} hint="met vs not met, same criteria" />
      <Stat label="Shared applicable" value={String(result.n)} hint="criteria both rated met or not met" />
      <Stat
        label="Applicability splits"
        value={String(result.applicabilityDisagreements)}
        hint="one rater said N/A, the other did not"
      />
    </div>
  );
}
