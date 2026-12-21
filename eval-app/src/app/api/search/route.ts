import { NextResponse } from "next/server";
import { listPatients } from "@/lib/corpus";
import { requireDoctor, respond } from "@/lib/guard";
import { getStore } from "@/lib/server";
import { rankSearch, type SearchEntry } from "@/lib/search";

/** Command-palette search over patients and conversations: ?q=text. */
export async function GET(req: Request) {
  return respond(async () => {
    await requireDoctor();
    const q = new URL(req.url).searchParams.get("q") ?? "";
    const gateway = await getStore();
    const [patients, conversations] = await Promise.all([
      listPatients(gateway),
      gateway.select("conversations", {}, { columns: ["session_key", "patient_id", "session_id", "turn_count", "is_fixture"] }),
    ]);
    const names = new Map(patients.map((p) => [p.patient_id, p.name]));
    const entries: SearchEntry[] = [
      ...patients.map((p) => ({
        kind: "patient" as const,
        title: p.name,
        subtitle: `${p.patient_id} · ${p.age ?? "?"}${p.sex ?? ""} · ${p.nationality ?? ""}`,
        href: `/patients/${p.patient_id}`,
        haystack: `${p.name} ${p.patient_id} ${p.nationality ?? ""}`,
      })),
      ...conversations.map((c) => ({
        kind: "chat" as const,
        title: `${names.get(c.patient_id) ?? c.patient_id} · ${c.session_id}`,
        subtitle: `${c.session_key} · ${c.turn_count} messages`,
        href: `/chats/${c.session_key}`,
        haystack: `${names.get(c.patient_id) ?? ""} ${c.session_key} chat conversation`,
      })),
    ];
    return NextResponse.json({ results: rankSearch(entries, q) });
  });
}
