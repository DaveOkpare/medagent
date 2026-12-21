import { notFound, redirect } from "next/navigation";
import { EmptyState, PageHeader, Pill } from "@/components/ui";
import { getCurrentDoctor } from "@/lib/auth";
import { getComparison } from "@/lib/compare-service";
import { percentOf } from "@/lib/format";
import { getStore } from "@/lib/server";

const VERDICT_TEXT = { met: "Met", not_met: "Not met", na: "n/a" } as const;

export default async function ComparePage({ params }: { params: Promise<{ key: string }> }) {
  const [{ key }, doctor] = await Promise.all([params, getCurrentDoctor()]);
  if (!doctor?.isAdmin) redirect("/");
  const comparison = await getComparison(await getStore(), key);
  if (!comparison) {
    return (
      <div className="mx-auto max-w-[900px] px-4 py-6">
        <EmptyState title="Not comparable yet">Both raters must submit before their ratings can be compared.</EmptyState>
      </div>
    );
  }
  const [a, b] = comparison.raters;
  const { agreement } = comparison;
  if (comparison.rows.length === 0) notFound();
  return (
    <div className="mx-auto max-w-[1100px] px-4 py-6 sm:px-6">
      <PageHeader
        title={`Comparison · ${key}`}
        crumbs={[{ label: "Admin", href: "/admin" }, { label: key }]}
        subtitle={`${a.raterId} and ${b.raterId}. Agreement is computed over criteria both marked applicable.`}
      />
      <div className="mb-5 flex flex-wrap gap-2">
        <Pill tone="accent">{agreement.percentAgreement === null ? "no overlap" : `${percentOf(agreement.agreed, agreement.n)}% agree (${agreement.agreed}/${agreement.n})`}</Pill>
        <Pill>kappa {agreement.kappa === null ? "n/a" : agreement.kappa.toFixed(2)}</Pill>
        <Pill tone={agreement.applicabilityDisagreements ? "warn" : "neutral"}>{agreement.applicabilityDisagreements} applicability differences</Pill>
        {comparison.judgeAgreement.map((value, i) => <Pill key={i} tone="tool">{comparison.raters[i].raterId} vs judge {value === null ? "n/a" : `${Math.round(value * 100)}%`}</Pill>)}
      </div>
      <div className="card overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-border text-xs uppercase text-ink-faint">
            <tr><th className="p-2">Msg</th><th className="p-2">Criterion</th><th className="p-2">Judge</th><th className="p-2">{a.raterId}</th><th className="p-2">{b.raterId}</th></tr>
          </thead>
          <tbody className="divide-y divide-border">
            {comparison.rows.map((row) => (
              <tr key={`${row.turnIndex}:${row.criterion.id}`} className={row.isDisagreement ? "bg-warn/10" : undefined}>
                <td className="p-2 tabular-nums text-ink-muted">#{row.turnIndex + 1} {row.turnRole === "user" ? "patient" : "assistant"}</td>
                <td className="p-2"><div className="font-medium text-ink">{row.criterion.title}</div><div className="text-xs text-ink-muted">{row.criterion.matchCriteria}</div></td>
                <td className="p-2">{row.judgeVerdict ? VERDICT_TEXT[row.judgeVerdict] : "—"}</td>
                {[row.a, row.b].map((entry, i) => (
                  <td key={i} className="p-2 align-top">{entry ? VERDICT_TEXT[entry.verdict] : "—"}{entry?.comment && <div className="text-xs text-ink-muted">{entry.comment}</div>}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
