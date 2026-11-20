import { CheckCircle2, PencilLine, UserRound } from "lucide-react";
import { allContributions, getCurrentDoctor } from "@/lib/auth";

export const dynamic = "force-dynamic";
export const metadata = { title: "Contributors · MedAgent Review" };

export default async function ContributorsPage() {
  const me = await getCurrentDoctor();
  const rows = allContributions();
  const seesNames = (doctorId: string) => me?.isAdmin === true || doctorId === me?.id;

  return (
    <div className="mx-auto max-w-2xl px-4 py-10 sm:px-6">
      <h1 className="text-2xl font-semibold tracking-tight text-ink">Contributors</h1>
      <p className="mt-1 text-sm text-ink-muted">
        Every reviewer&apos;s verified sessions and edits; names show only for you and to admins. Thank you for the careful work.
      </p>

      <div className="mt-6 card overflow-hidden">
        {rows.length === 0 ? (
          <p className="p-8 text-center text-sm text-ink-muted">No contributions recorded yet.</p>
        ) : (
          <ul className="divide-y divide-border">
            {rows.map((r) => (
              <li
                key={r.doctor.id}
                className={r.doctor.id === me?.id ? "bg-accent/[0.04]" : undefined}
              >
                <div className="flex items-center gap-3 px-5 py-4">
                  <span className="grid h-9 w-9 place-items-center rounded-full bg-surface-2 text-ink-muted">
                    <UserRound className="h-4 w-4" />
                  </span>
                  <div className="min-w-0">
                    <p className="truncate font-medium text-ink">
                      <span className="mr-2 font-mono text-xs text-ink-faint">{r.doctor.raterId}</span>
                      {seesNames(r.doctor.id) ? r.doctor.fullName : "Reviewer"}
                      {r.doctor.id === me?.id && <span className="ml-2 text-xs text-accent">you</span>}
                      {r.doctor.isAdmin && <span className="ml-2 chip py-0 text-[10px]">admin</span>}
                    </p>
                    {seesNames(r.doctor.id) && <p className="truncate text-xs text-ink-faint">{r.doctor.email}</p>}
                  </div>
                  <div className="ml-auto flex items-center gap-4 text-sm">
                    <span className="inline-flex items-center gap-1.5 text-ok" title="Sessions verified">
                      <CheckCircle2 className="h-4 w-4" />
                      {r.sessionsVerified}
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-ink-muted" title="Edits saved">
                      <PencilLine className="h-4 w-4" />
                      {r.turnsEdited}
                    </span>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
