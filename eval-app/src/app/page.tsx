import Link from "next/link";
import { ArrowRight, CheckCircle2, Database, FlaskConical, MapPinned, MessageSquareText, Stethoscope, Users } from "lucide-react";
import { Pill, ProgressBar, Stat } from "@/components/ui";
import { getCurrentDoctor } from "@/lib/auth";
import { loadDashboard } from "@/lib/dashboard";
import { formatDateTime, percentOf } from "@/lib/format";
import { getStore } from "@/lib/server";
import { redirect } from "next/navigation";

export default async function HomePage() {
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect("/login");
  const data = await loadDashboard(await getStore(), doctor);
  const greeting = doctor.fullName.trim() || "doctor";
  const open = data.queue.filter((q) => q.raterStatus !== "submitted");

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-8 sm:px-6">
      <div className="mb-8">
        <h1 className="text-3xl font-semibold tracking-tight text-ink">Hello, {greeting}</h1>
        <p className="mt-1 max-w-2xl text-ink-muted">
          You are validating a synthetic African primary-care dataset: patient records, the chats built on them, and the criteria that judge those chats. Nothing here is a real patient.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Patients" value={data.patients} icon={<Users className="h-4 w-4" />} hint="in the imported corpus" />
        <Stat label="EMR validated" value={`${percentOf(data.validatedEncounters, data.encounters)}%`} icon={<CheckCircle2 className="h-4 w-4" />} hint={`${data.validatedEncounters} of ${data.encounters} encounters · ${data.flaggedEncounters} flagged`} />
        <Stat label="Chats to review" value={open.length} icon={<MessageSquareText className="h-4 w-4" />} hint={`${data.queue.length} assigned to you · ${data.conversations} in total`} />
        <Stat label="Your checks" value={data.myValidations} icon={<Stethoscope className="h-4 w-4" />} hint={`${data.myEdits.length > 0 ? "latest corrections below" : "no corrections yet"}`} />
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-[1.4fr_1fr]">
        <section>
          <h2 className="section-title mb-3">Your queue</h2>
          {data.queue.length === 0 ? (
            <div className="card p-6 text-sm text-ink-muted">
              No chat is assigned to you yet. An admin assigns two raters to each chat; meanwhile you can{" "}
              <Link href="/chats" className="font-medium text-accent hover:underline">read the chats</Link> or validate EMR records.
            </div>
          ) : (
            <ul className="space-y-2.5">
              {data.queue.map((item) => (
                <li key={item.sessionKey}>
                  <Link href={`/chats/${item.sessionKey}`} className="card group flex items-center gap-4 p-4 transition hover:border-accent/50 hover:shadow-lift">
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
              <Link href={`/patients/${data.nextEncounter.patientId}/encounters/${data.nextEncounter.eventIndex}`} className="card group flex items-center gap-3 border-accent/40 bg-accent/5 p-4 transition hover:shadow-lift">
                <Stethoscope className="h-5 w-5 text-accent" />
                <div className="flex-1"><div className="font-medium text-ink">Next EMR record to check</div><div className="text-xs text-ink-muted">{data.nextEncounter.patientName} · visit {data.nextEncounter.eventIndex}</div></div>
                <ArrowRight className="h-4 w-4 text-accent" />
              </Link>
            )}
            {[
              { href: "/chats", icon: MessageSquareText, title: "Read a chat", text: "Messages, the scenario, rubrics and the judge's verdicts." },
              { href: "/labs", icon: FlaskConical, title: "Browse labs, imaging, prescriptions", text: "Each result beside the visit it belongs to." },
              { href: "/map", icon: MapPinned, title: "See how a patient connects", text: "Biodata → encounters → results → the chats that cite them." },
            ].map(({ href, icon: Icon, title, text }) => (
              <Link key={href} href={href} className="card group flex items-center gap-3 p-4 transition hover:border-accent/50 hover:shadow-lift">
                <Icon className="h-5 w-5 text-ink-muted group-hover:text-accent" />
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
