import { NextResponse } from "next/server";
import { requireAdmin, respond } from "@/lib/guard";
import { importCorpus } from "@/lib/import-service";
import { corpusDir, getStore } from "@/lib/server";

/** Re-imports the exported corpus (patients, encounters, conversation records) into the active backend. */
export async function POST() {
  return respond(async () => {
    await requireAdmin();
    return NextResponse.json(await importCorpus(await getStore(), corpusDir()));
  });
}
