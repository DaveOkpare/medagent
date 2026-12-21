import Link from "next/link";
import { MessageSquareText } from "lucide-react";
import { citingSessions, type Citation } from "@/lib/citations";

/** Chips linking to the chats (and the messages) that cite a record. */
export function CitedBy({ citations }: { citations: Citation[] }) {
  const sessions = citingSessions(citations);
  if (sessions.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-xs text-ink-muted">
      <MessageSquareText className="h-3.5 w-3.5" />
      <span>Cited by</span>
      {sessions.map((session) => {
        const first = session.turns[0];
        const href = `/chats/${session.sessionKey}${first === undefined ? "" : `?turn=${first}`}`;
        return (
          <Link key={session.sessionKey} href={href} className="pill pill-accent hover:underline">
            {session.sessionId}
            {session.turns.length > 0 && ` · msg ${session.turns.map((t) => t + 1).join(", ")}`}
          </Link>
        );
      })}
    </div>
  );
}
