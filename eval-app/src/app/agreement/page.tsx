import Link from "next/link";
import { redirect } from "next/navigation";
import { EmptyState, PageHeader, Stat } from "@/components/ui";
import { getCurrentDoctor } from "@/lib/auth";
import { getAgreementSummary } from "@/lib/compare-service";
import { percentOf } from "@/lib/format";
import { getStore } from "@/lib/server";

export default async function AgreementPage() {
  const doctor = await getCurrentDoctor();
  if (!doctor?.isAdmin) redirect("/");
  const summary = await getAgreementSummary(await getStore());
  const { pooled, judge } = summary;
  return (
    <div className="mx-auto max-w-[1000px] px-4 py-6 sm:px-6">
      <PageHeader title="Agreement" subtitle="How often two doctors who rated the same chat give the same verdict, and how often they match the LLM judge." />
      <div className="mb-6 grid gap-3 sm:grid-cols-4">
        <Stat label="Double-rated chats" value={summary.sessions.length} hint={`of ${summary.totalSessions}`} />
        <Stat label="Doctor vs doctor" value={pooled.percentAgreement === null ? "—" : `${Math.round(pooled.percentAgreement * 100)}%`} hint={`${pooled.agreed}/${pooled.n} criteria`} />
        <Stat label="Cohen's kappa" value={pooled.kappa === null ? "—" : pooled.kappa.toFixed(2)} hint="chance-corrected" />
        <Stat label="Doctor vs judge" value={judge.compared ? `${percentOf(judge.agreed, judge.compared)}%` : "—"} hint={`${judge.agreed}/${judge.compared} verdicts`} />
      </div>
      {summary.sessions.length === 0 ? (
        <EmptyState title="Nothing to compare yet">Agreement appears once two raters have submitted the same chat.</EmptyState>
      ) : (
        <div className="card divide-y divide-border">
          {summary.sessions.map((s) => (
            <Link key={s.sessionKey} href={`/admin/compare/${s.sessionKey}`} className="flex items-center gap-3 p-3 text-sm hover:bg-surface-2">
              <span className="flex-1 font-medium">{s.sessionKey}</span>
              <span className="text-ink-muted">{s.raterIds.join(" × ")}</span>
              <span className="tabular-nums">{s.agreement.percentAgreement === null ? "—" : `${Math.round(s.agreement.percentAgreement * 100)}%`}</span>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
