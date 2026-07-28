import { notFound } from "next/navigation";
import { FileText } from "lucide-react";
import { getFullEmr, getPatient } from "@/lib/repo";
import { EmrTimeline } from "@/components/atlas/emr-timeline";
import { BackButton } from "@/components/back-button";

export const dynamic = "force-dynamic";

export default async function PatientAtlasPage({
  params,
}: {
  params: Promise<{ mrn: string }>;
}) {
  const { mrn } = await params;
  const patient = await getPatient(mrn);
  if (!patient) notFound();
  const timeline = await getFullEmr(mrn);
  const ageLabel = patient.age < 2 ? `${Math.round(patient.age * 12)} months` : `${patient.age}y`;

  return (
    <div className="mx-auto max-w-4xl px-4 py-8 sm:px-6">
      <BackButton />

      <div className="mb-6 flex items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <FileText className="h-5 w-5 text-accent" />
            <h1 className="text-2xl font-semibold tracking-tight text-ink">Patient Atlas</h1>
          </div>
          <p className="mt-1 text-sm text-ink-muted">
            <span className="font-medium text-ink">{patient.name}</span> · {patient.mrnNo} · {ageLabel} · {patient.sex} ·{" "}
            {patient.nationality}
          </p>
          {patient.medicalConditions.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {patient.medicalConditions.map((c) => (
                <span key={c} className="chip">{c}</span>
              ))}
            </div>
          )}
        </div>
        <span className="chip shrink-0">{timeline.length} detailed encounters</span>
      </div>

      <p className="mb-4 text-sm text-ink-muted">
        The complete longitudinal record. Use this to verify any clinical detail the AI cites — diagnoses, lab values,
        medications, and the doctor&apos;s own notes — against the source of truth.
      </p>

      <EmrTimeline timeline={timeline} />
    </div>
  );
}
