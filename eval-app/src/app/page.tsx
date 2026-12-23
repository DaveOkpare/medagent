import Link from "next/link";
import { ArrowRight, CheckCircle2, Database, FlaskConical, MapPinned, MessageSquareText, Stethoscope, Users } from "lucide-react";
import { ClaimButton } from "@/components/claim-button";
import { IconTile, Pill, ProgressBar, ProgressRing, Stat, type TileTone } from "@/components/ui";
import { getCurrentDoctor } from "@/lib/auth";
import { encouragementFor, loadDashboard, type Dashboard } from "@/lib/dashboard";
import { formatDateTime, percentOf } from "@/lib/format";
import { getStore } from "@/lib/server";
import { redirect } from "next/navigation";

function startingPoint(openChat: string | undefined, nextEncounter: { patientId: string; eventIndex: number } | null): { href: string; label: string } {
  if (openChat) return { href: `/chats/${openChat}`, label: "Continue your chat" };
  if (nextEncounter) return { href: `/patients/${nextEncounter.patientId}/encounters/${nextEncounter.eventIndex}`, label: "Check the next record" };
  return { href: "/chats", label: "Read a chat" };
}

function ClaimPanel({ claim, isAdmin }: { claim: Dashboard["claim"]; isAdmin: boolean }) {
  if (isAdmin) return <p className="text-sm text-ink-muted">As admin you can open and mark any chat from the <Link href="/chats" className="font-medium text-accent hover:underline">Chats page</Link>.</p>;
  return (
    <div className="card flex flex-wrap items-center gap-3 p-4">
      {claim.evalAvailable && !claim.atLimit ? (
        <ClaimButton url="/api/queue/next" label="Take my next chat" openAfter />
      ) : (
        <span className="text-sm text-ink-muted">{claim.atLimit ? "Submit one of your open chats to take another." : "No evaluation chat is left for you right now."}</span>
      )}
      {claim.trainingOpen ? (
        claim.trainingAvailable && !claim.atLimit && <ClaimButton url="/api/queue/next-train" label="Take a training chat" openAfter className="btn-ghost" />
      ) : (
        <span className="ml-auto text-xs text-ink-faint" title="Training chats open once every evaluation chat has two submitted reviews">
          Training chats unlock when every evaluation chat is scored twice ({claim.evalScoredTwice}/{claim.evalTotal})
        </span>
      )}
    </div>
  );
}

export default async function HomePage() {
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect("/login");
  const data = await loadDashboard(await getStore(), doctor);
  const greeting = doctor.fullName.trim() || "doctor";
  const open = data.queue.filter((q) => q.raterStatus !== "submitted");
  const mood = encouragementFor(data);
  const markedCriteria = data.queue.reduce((n, q) => n + q.ratedCount, 0);
  const criteriaToMark = data.queue.reduce((n, q) => n + q.criteriaCount, 0);
  const start = startingPoint(open[0]?.sessionKey, data.nextEncounter);

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-8 sm:px-6">
      <section className="hero rise mb-6 flex flex-col gap-6 p-6 sm:flex-row sm:items-center sm:p-8">
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium text-white/80">Welcome back</p>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight">{greeting}</h1>
          <p className="mt-3 text-lg font-medium">{mood.headline}</p>
          <p className="mt-1 max-w-xl text-white/85">{mood.detail}</p>
          <div className="mt-5 flex flex-wrap gap-2.5">
            <Link href={start.href} className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2.5 text-sm font-semibold text-ink shadow-lift transition hover:-translate-y-px">
              {start.label} <ArrowRight className="h-4 w-4" />
            </Link>
            <Link href="/how-to" className="inline-flex items-center rounded-lg border border-white/40 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-white/10">How to validate</Link>
          </div>
        </div>
        <div className="flex gap-6 sm:gap-8">
          <div className="flex flex-col items-center gap-2 text-center text-sm font-medium"><ProgressRing light value={data.myValidations} max={data.encounters} label="Records you checked" />Records you checked</div>
          <div className="flex flex-col items-center gap-2 text-center text-sm font-medium"><ProgressRing light value={markedCriteria} max={criteriaToMark} label="Criteria you marked" />Criteria you marked</div>
        </div>
      </section>

      <div className="rise grid gap-4 sm:grid-cols-2 lg:grid-cols-4" style={{ "--rise-delay": "0.08s" } as React.CSSProperties}>
        <Stat label="Patients" value={data.patients} icon={<Users className="h-5 w-5" />} hint="in the imported corpus" tone="user" />
        <Stat label="EMR validated" value={`${percentOf(data.validatedEncounters, data.encounters)}%`} icon={<CheckCircle2 className="h-5 w-5" />} hint={`${data.validatedEncounters} of ${data.encounters} visits · ${data.flaggedEncounters} flagged`} tone="ok" />
        <Stat label="Chats to review" value={open.length} icon={<MessageSquareText className="h-5 w-5" />} hint={`${data.queue.length} assigned to you · ${data.conversations} in total`} tone="reason" />
        <Stat label="Your checks" value={data.myValidations} icon={<Stethoscope className="h-5 w-5" />} hint={data.myEdits.length > 0 ? "latest corrections below" : "no corrections yet"} tone="tool" />
      </div>

      <div className="rise mt-8 grid gap-6 lg:grid-cols-[1.4fr_1fr]" style={{ "--rise-delay": "0.16s" } as React.CSSProperties}>
        <section>
          <h2 className="section-title mb-3">Your queue</h2>
          <ClaimPanel claim={data.claim} isAdmin={doctor.isAdmin} />
          {data.queue.length === 0 ? (
            <div className="card mt-3 p-6 text-sm text-ink-muted">
              Nothing is in your queue yet. Take a chat above, or{" "}
              <Link href="/chats" className="font-medium text-accent hover:underline">read the chats</Link> or validate EMR records meanwhile.
            </div>
          ) : (
            <ul className="mt-3 space-y-2.5">
              {data.queue.map((item) => (
                <li key={item.sessionKey}>
                  <Link href={`/chats/${item.sessionKey}`} className="card card-lift group flex items-center gap-4 p-4">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-ink">{item.patientName}</span>
                        <Pill>{item.sessionKey.split("_")[1]}</Pill>
                        {item.isFixture && <Pill tone="warn">Sample</Pill>}
                        {item.raterStatus === "submitted" && <Pill tone="ok">Submitted</Pill>}
                      </div>
                      <p className="mt-0.5 truncate text-sm text-ink-muted">{item.topics.join(" · ")}</p>
                      <div className="mt-2 flex items-center gap-3"><div className="flex-1"><ProgressBar value={item.ratedCount} max={item.criteriaCount} tone="ok" label="Criteria marked" /></div><span className="text-xs tabular-nums text-ink-muted">{item.ratedCount}/{item.criteriaCount} marked</span></div>
                    </div>
                    <ArrowRight className="h-4 w-4 text-ink-faint transition group-hover:translate-x-0.5 group-hover:text-accent" />
                  </Link>
                </li>
              ))}
            </ul>
          )}

          <h2 className="section-title mb-3 mt-8">Your latest corrections</h2>
          {data.myEdits.length === 0 ? (
            <p className="text-sm text-ink-muted">When you fix an EMR value or a message, it is listed here. The original always stays on record.</p>
          ) : (
            <ul className="divide-y divide-border rounded-xl border border-border bg-surface">
              {data.myEdits.map((edit) => (
                <li key={edit.id} className="px-4 py-2.5 text-sm">
                  <div className="flex items-center gap-2 text-xs text-ink-muted"><Pill>{edit.entity_type}</Pill><span className="font-mono">{edit.field}</span><span>{formatDateTime(edit.created_at)}</span></div>
                  <div className="mt-0.5 truncate text-ink">“{edit.reason}”</div>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section>
          <h2 className="section-title mb-3">Start somewhere</h2>
          <div className="space-y-2.5">
            {data.nextEncounter && (
              <Link href={`/patients/${data.nextEncounter.patientId}/encounters/${data.nextEncounter.eventIndex}`} className="card card-lift group flex items-center gap-3 border-accent/40 bg-accent/5 p-4">
                <IconTile tone="accent"><Stethoscope className="h-5 w-5" /></IconTile>
                <div className="flex-1"><div className="font-medium text-ink">Next EMR record to check</div><div className="text-xs text-ink-muted">{data.nextEncounter.patientName} · visit {data.nextEncounter.eventIndex}</div></div>
                <ArrowRight className="h-4 w-4 text-accent" />
              </Link>
            )}
            {[
              { href: "/chats", icon: MessageSquareText, tone: "reason", title: "Read a chat", text: "Messages, the scenario, rubrics and the judge's verdicts." },
              { href: "/labs", icon: FlaskConical, tone: "tool", title: "Browse labs, imaging, prescriptions", text: "Each result beside the visit it belongs to." },
              { href: "/map", icon: MapPinned, tone: "user", title: "See how a patient connects", text: "Biodata → encounters → results → the chats that cite them." },
            ].map(({ href, icon: Icon, tone, title, text }) => (
              <Link key={href} href={href} className="card card-lift group flex items-center gap-3 p-4">
                <IconTile tone={tone as TileTone}><Icon className="h-5 w-5" /></IconTile>
                <div className="flex-1"><div className="font-medium text-ink">{title}</div><div className="text-xs text-ink-muted">{text}</div></div>
                <ArrowRight className="h-4 w-4 text-ink-faint group-hover:text-accent" />
              </Link>
            ))}
            <Link href="/how-to" className="block text-center text-sm font-medium text-accent hover:underline">New here? Read How to validate →</Link>
          </div>
          <p className="mt-6 flex items-center gap-1.5 text-[11px] text-ink-faint"><Database className="h-3 w-3" /> Data store: {data.backend === "supabase" ? "Supabase (Postgres)" : "local SQLite"} · Signed in as {doctor.role}</p>
        </section>
      </div>
    </div>
  );
}
