import Link from "next/link";
import { EmptyState, Pill } from "@/components/ui";
import { listConversationSummaries } from "@/lib/corpus";
import { getStore } from "@/lib/server";
import { MessageSquareText } from "lucide-react";

export default async function PatientChatsPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const summaries = await listConversationSummaries(await getStore(), id);
  if (summaries.length === 0) {
    return <EmptyState title="No conversation imported for this patient" icon={<MessageSquareText className="h-6 w-6" />}>The patient has more sessions in the corpus; see the Map tab for every session and the records it cites. Conversations appear here once the pipeline has written them.</EmptyState>;
  }
  return (
    <ul className="space-y-2.5">
      {summaries.map((s) => (
        <li key={s.session_key}>
          <Link href={`/chats/${s.session_key}`} className="card block p-4 transition hover:border-accent/50 hover:shadow-lift">
            <div className="flex items-center gap-2"><span className="font-semibold text-ink">Session {s.session_id}</span>{s.is_fixture && <Pill tone="warn">Sample</Pill>}<span className="text-xs text-ink-muted">{s.turn_count} messages</span></div>
            <p className="mt-1 text-sm text-ink-muted">{s.themes.join(" · ")}</p>
          </Link>
        </li>
      ))}
    </ul>
  );
}
