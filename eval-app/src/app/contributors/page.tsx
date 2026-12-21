import { Users } from "lucide-react";
import { Avatar, EmptyState, PageHeader } from "@/components/ui";
import { listContributors, totalContributions } from "@/lib/contributors";
import { getStore } from "@/lib/server";

export default async function ContributorsPage() {
  const contributors = await listContributors(await getStore());
  return (
    <div className="mx-auto max-w-[900px] px-4 py-6 sm:px-6">
      <PageHeader title="Contributors" subtitle="The doctors who have corrected records, validated them or rated chats. Counts only; identities in exports stay anonymised." />
      {contributors.length === 0 ? (
        <EmptyState title="No contributions yet" icon={<Users className="h-6 w-6" />}>Validate a record or mark a message and you will show up here.</EmptyState>
      ) : (
        <div className="card divide-y divide-border">
          {contributors.map((c) => (
            <div key={c.raterId} className="flex flex-wrap items-center gap-4 p-4">
              <Avatar name={c.fullName} />
              <div className="min-w-[160px] flex-1"><div className="font-medium text-ink">{c.fullName}</div><div className="text-xs text-ink-muted">{c.raterId} · {c.role} · {totalContributions(c)} actions</div></div>
              <dl className="flex gap-5 text-center text-xs text-ink-muted">
                {([["Corrections", c.edits], ["Validated", c.validations], ["Ratings", c.ratings], ["Reviews", c.submissions]] as const).map(([label, value]) => (
                  <div key={label}><dd className="text-lg font-semibold tabular-nums text-ink">{value}</dd><dt>{label}</dt></div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
