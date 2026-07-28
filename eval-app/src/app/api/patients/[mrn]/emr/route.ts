import { NextResponse } from "next/server";
import { getFullEmr, getPatient } from "@/lib/repo";

export async function GET(
  _req: Request,
  { params }: { params: Promise<{ mrn: string }> },
) {
  const { mrn } = await params;
  const patient = await getPatient(mrn);
  if (!patient) return NextResponse.json({ error: "not found" }, { status: 404 });
  const timeline = await getFullEmr(mrn);
  return NextResponse.json({ mrnNo: mrn, patientName: patient.name, timeline });
}
