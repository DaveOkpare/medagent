import { NextResponse } from "next/server";
import { getEncounterSummaries, getPatient } from "@/lib/repo";

export async function GET(
  _req: Request,
  { params }: { params: Promise<{ mrn: string }> },
) {
  const { mrn } = await params;
  const patient = await getPatient(mrn);
  if (!patient) return NextResponse.json({ error: "not found" }, { status: 404 });
  const encounterSummaries = await getEncounterSummaries(mrn);
  return NextResponse.json({ patient, encounterSummaries });
}
