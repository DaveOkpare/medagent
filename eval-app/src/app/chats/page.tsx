import Link from "next/link";
import { ArrowRight, Lock, MessageSquareText } from "lucide-react";
import { EmptyState, PageHeader, Pill, ProgressBar } from "@/components/ui";
import { listQueue } from "@/lib/assignment-service";
import { getCurrentDoctor } from "@/lib/auth";
import { listConversationSummaries, listPatients } from "@/lib/corpus";
import { getStore } from "@/lib/server";

export default async function ChatsPage({ searchParams }: { searchParams: Promise<{ filter?: string }> }) {
  const [{ filter }, doctor, gateway] = await Promise.all([searchParams, getCurrentDoctor(), getStore()]);
  if (!doctor) return null;
  const [summaries, patients, queue] = await Promise.all([listConversationSummaries(gateway), listPatients(gateway), listQueue(gateway, doctor)]);
  const mine = new Map(queue.map((item) => [item.sessionKey, item]));
  const names = new Map(patients.map((p) => [p.patient_id, p]));
  const shown = filter === "mine" ? summaries.filter((s) => mine.has(s.session_key)) : summaries;

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-6 sm:px-6">
      <PageHeader
        title="Chats"
        subtitle="Read any conversation. Chats assigned to you are the ones you mark, criterion by criterion, and submit."
        actions={
          <div className="inline-flex overflow-hidden rounded-lg border border-border text-sm">
            <Link href="/chats" className={`px-3 py-1.5 ${filter !== "mine" ? "bg-surface-2 font-medium text-ink" : "text-ink-muted"}`}>All ({summaries.length})</Link>
            <Link href="/chats?filter=mine" className={`px-3 py-1.5 ${filter === "mine" ? "bg-surface-2 font-medium text-ink" : "text-ink-muted"}`}>Assigned to me ({queue.length})</Link>
          </div>
        }
      />
      {shown.length === 0 ? (
        <EmptyState title={filter === "mine" ? "Nothing is assigned to you yet" : "No conversations imported"} icon={<MessageSquareText className="h-6 w-6" />}>
          {filter === "mine" ? "An admin assigns chats from the Admin page. You can still read every chat under All." : "An admin can import the exported corpus from the Admin page."}
        </EmptyState>
      ) : (
        <ul className="space-y-2.5">
          {shown.map((summary) => {
            const item = mine.get(summary.session_key);
            const patient = names.get(summary.patient_id);
            return (
              <li key={summary.session_key}>
                <Link href={`/chats/${summary.session_key}`} className="card group flex items-center gap-4 p-4 transition hover:border-accent/50 hover:shadow-lift">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-ink">{patient?.name ?? summary.patient_id}</span>
                      <span className="text-sm text-ink-muted">{patient?.age ?? "?"} y · {patient?.sex} · {patient?.nationality}</span>
                      <Pill>{summary.session_id}</Pill>
                      {summary.is_fixture && <Pill tone="warn" title="Sample conversation built from a real brief and rubric">Sample</Pill>}
                      {item?.raterStatus === "submitted" && <Pill tone="ok"><Lock className="h-3 w-3" />Submitted</Pill>}
                    </div>
                    <p className="mt-1 truncate text-sm text-ink-muted">{summary.themes.join(" · ")}</p>
                    <p className="mt-0.5 text-xs text-ink-faint">{summary.turn_count} messages · {summary.segment_count} segment{summary.segment_count === 1 ? "" : "s"}</p>
                  </div>
                  {item ? (
                    <div className="w-40 shrink-0">
                      <div className="mb-1 flex justify-between text-[11px] text-ink-muted"><span>Assigned to you</span><span className="tabular-nums">{item.ratedCount}/{item.criteriaCount}</span></div>
                      <ProgressBar value={item.ratedCount} max={item.criteriaCount} tone="ok" label="Your progress" />
                    </div>
                  ) : (
                    <span className="text-xs text-ink-faint">read only</span>
                  )}
                  <ArrowRight className="h-4 w-4 shrink-0 text-ink-faint transition group-hover:translate-x-0.5 group-hover:text-accent" />
                </Link>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
