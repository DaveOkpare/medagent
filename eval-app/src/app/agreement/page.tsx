import Link from "next/link";
import { redirect } from "next/navigation";
import { AdminOnly } from "@/components/admin/admin-only";
import { AgreementStats } from "@/components/admin/agreement-stats";
import { formatKappa, formatPercent } from "@/lib/agreement";
import { getCurrentDoctor } from "@/lib/auth";
import { getAgreementSummary } from "@/lib/rating-repo";

export const dynamic = "force-dynamic";
export const metadata = { title: "Agreement · MedAgent Review" };

export default async function AgreementPage() {
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect("/login?next=/agreement");
  if (!doctor.isAdmin) return <AdminOnly />;

  const { pooled, sessions, totalSessions } = await getAgreementSummary();

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-8 sm:px-6">
      <h1 className="text-2xl font-semibold tracking-tight text-ink">Inter-rater agreement</h1>
      <p className="mb-6 mt-1 text-sm text-ink-muted">
        {sessions.length} of {totalSessions} sessions are double-rated. Agreement is over criteria both raters marked
        applicable (met or not met); pooled figures sum every session&apos;s counts rather than averaging percentages.
      </p>

      <h2 className="mb-2 text-sm font-semibold text-ink">Pooled</h2>
      <AgreementStats result={pooled} />

      <h2 className="mb-2 mt-8 text-sm font-semibold text-ink">Per session</h2>
      <div className="card overflow-hidden">
        {sessions.length === 0 ? (
          <p className="p-8 text-center text-sm text-ink-muted">No double-rated sessions yet.</p>
        ) : (
          <table className="w-full text-sm">
            <thead className="bg-surface-2/60 text-left text-xs uppercase tracking-wide text-ink-faint">
              <tr>
                <th className="px-4 py-2">Session</th>
                <th className="px-4 py-2">Raters</th>
                <th className="px-4 py-2 text-right">% agreement</th>
                <th className="px-4 py-2 text-right">Kappa</th>
                <th className="px-4 py-2 text-right">Shared n</th>
                <th className="px-4 py-2" />
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {sessions.map((s) => (
                <tr key={s.sessionId}>
                  <td className="px-4 py-2 font-medium text-ink">{s.sessionId}</td>
                  <td className="px-4 py-2 font-mono text-xs text-ink-muted">{s.raterIds.join(" · ")}</td>
                  <td className="px-4 py-2 text-right">{formatPercent(s.agreement.percentAgreement)}</td>
                  <td className="px-4 py-2 text-right">{formatKappa(s.agreement.kappa)}</td>
                  <td className="px-4 py-2 text-right text-ink-muted">{s.agreement.n}</td>
                  <td className="px-4 py-2 text-right">
                    <Link href={`/admin/compare/${s.sessionId}`} className="text-accent hover:underline">
                      Compare
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
