import Link from "next/link";
import { redirect } from "next/navigation";
import clsx from "clsx";
import { AdminOnly } from "@/components/admin/admin-only";
import { AgreementStats } from "@/components/admin/agreement-stats";
import { VerdictPill } from "@/components/admin/verdict-pill";
import { WeightBadge } from "@/components/review/rubric-verdict-modal";
import { getCurrentDoctor } from "@/lib/auth";
import { getComparison, type ComparisonRow, type SessionComparison } from "@/lib/rating-repo";
import { formatCategory, SIDE_LABEL, SIDES } from "@/lib/rubrics";
import { formatScore } from "@/lib/scoring";

export const dynamic = "force-dynamic";
export const metadata = { title: "Compare · MedAgent Review" };

function RaterCell({ rating, isPenalty }: { rating: ComparisonRow["a"]; isPenalty: boolean }) {
  return (
    <div className="min-w-0">
      <VerdictPill verdict={rating?.verdict ?? null} isPenalty={isPenalty} />
      {rating?.comment && <p className="mt-1 whitespace-pre-wrap text-xs text-ink-muted">{rating.comment}</p>}
    </div>
  );
}

function CompareRow({ row }: { row: ComparisonRow }) {
  const isPenalty = row.criterion.weight < 0;
  return (
    <li
      className={clsx(
        "grid gap-3 border-b border-border px-4 py-3 md:grid-cols-[1fr_180px_180px]",
        row.isDisagreement && "border-l-4 border-l-warn bg-warn/10",
      )}
    >
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <WeightBadge weight={row.criterion.weight} />
          <span className="text-sm font-medium text-ink">{row.criterion.title}</span>
          <span className="font-mono text-[11px] text-ink-faint">{row.criterion.id}</span>
          {row.criterion.custom && (
            <span className="chip py-0 text-[10px]" title="Added by a clinician during review">
              clinician · {row.criterion.custom.authorRaterId}
            </span>
          )}
          {row.isDisagreement && <span className="chip border-warn/40 bg-warn/10 py-0 text-[10px] text-warn">disagree</span>}
        </div>
        <p className="mt-1 text-[13px] leading-relaxed text-ink-muted">{row.criterion.matchCriteria}</p>
      </div>
      <RaterCell rating={row.a} isPenalty={isPenalty} />
      <RaterCell rating={row.b} isPenalty={isPenalty} />
    </li>
  );
}

function RaterHeader({ comparison }: { comparison: SessionComparison }) {
  return (
    <div className="grid gap-3 md:grid-cols-2">
      {comparison.raters.map((rater, i) => (
        <div key={rater.raterId} className="card px-4 py-3">
          <p className="flex items-center gap-2 text-sm font-medium text-ink">
            <span className="chip py-0 font-mono text-[10px]">{rater.raterId}</span>
            {rater.fullName}
          </p>
          <p className="mt-1 text-xs text-ink-faint">
            Submitted {new Date(rater.submittedAt).toLocaleString()} ·{" "}
            {SIDES.map((side) => `${SIDE_LABEL[side]} ${formatScore(comparison.scores[i][side].score)}`).join(" · ")}
          </p>
        </div>
      ))}
    </div>
  );
}

export default async function ComparePage({
  params,
  searchParams,
}: {
  params: Promise<{ sessionId: string }>;
  searchParams: Promise<{ only?: string }>;
}) {
  const { sessionId } = await params;
  const { only } = await searchParams;
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect(`/login?next=/admin/compare/${sessionId}`);
  if (!doctor.isAdmin) return <AdminOnly />;

  const comparison = await getComparison(sessionId);
  const onlyDisagreements = only === "disagreements";

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-8 sm:px-6">
      <Link href="/admin" className="text-sm text-ink-muted hover:text-ink">
        ← Admin
      </Link>
      <h1 className="mt-2 text-2xl font-semibold tracking-tight text-ink">Compare · {sessionId}</h1>

      {!comparison ? (
        <p className="mt-4 text-sm text-ink-muted">
          This session is not double-rated yet — the comparison opens once both raters have submitted.
        </p>
      ) : (
        <div className="mt-5 space-y-5">
          <RaterHeader comparison={comparison} />
          <AgreementStats result={comparison.agreement} />

          <div className="flex items-center gap-2 text-sm">
            <Link
              href={`/admin/compare/${sessionId}`}
              className={clsx("rounded-md px-3 py-1.5 font-medium", !onlyDisagreements ? "bg-surface-2 text-ink" : "text-ink-muted hover:text-ink")}
            >
              All criteria
            </Link>
            <Link
              href={`/admin/compare/${sessionId}?only=disagreements`}
              className={clsx("rounded-md px-3 py-1.5 font-medium", onlyDisagreements ? "bg-surface-2 text-ink" : "text-ink-muted hover:text-ink")}
            >
              Disagreements only ({comparison.rows.filter((r) => r.isDisagreement).length})
            </Link>
          </div>

          {SIDES.map((side) => {
            const rows = comparison.rows.filter((r) => r.criterion.side === side && (!onlyDisagreements || r.isDisagreement));
            const categories = [...new Set(rows.map((r) => r.criterion.category))];
            if (rows.length === 0) return null;
            return (
              <section key={side} className="card overflow-hidden">
                <h2 className="border-b border-border bg-surface-2/60 px-4 py-2 text-sm font-semibold text-ink">
                  {SIDE_LABEL[side]}
                </h2>
                {categories.map((category) => (
                  <div key={category}>
                    <h3 className="bg-surface-2 px-4 py-1 text-[11px] font-semibold uppercase tracking-wide text-ink-faint">
                      {formatCategory(category)}
                    </h3>
                    <ul>
                      {rows.filter((r) => r.criterion.category === category).map((row) => (
                        <CompareRow key={row.criterion.id} row={row} />
                      ))}
                    </ul>
                  </div>
                ))}
              </section>
            );
          })}
          {onlyDisagreements && comparison.rows.every((r) => !r.isDisagreement) && (
            <p className="text-sm text-ink-muted">The raters agree on every criterion.</p>
          )}
        </div>
      )}
    </div>
  );
}
