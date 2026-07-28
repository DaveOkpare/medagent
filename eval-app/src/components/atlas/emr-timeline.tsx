import clsx from "clsx";
import type { ClinicalNote, EncounterFull, Vitals } from "@/lib/types";

const VITAL_FIELDS: { key: keyof Vitals; label: string; unit?: string }[] = [
  { key: "BP", label: "Blood pressure" },
  { key: "PR", label: "Pulse", unit: "bpm" },
  { key: "tempCelsius", label: "Temp", unit: "°C" },
  { key: "RR", label: "Resp rate", unit: "/min" },
  { key: "oxygenSaturationPct", label: "SpO₂", unit: "%" },
  { key: "weightKg", label: "Weight", unit: "kg" },
  { key: "heightCm", label: "Height", unit: "cm" },
  { key: "muacCm", label: "MUAC", unit: "cm" },
  { key: "headCm", label: "Head circ.", unit: "cm" },
];

const NOTE_FIELDS: { key: keyof ClinicalNote; label: string }[] = [
  { key: "subjective", label: "Subjective" },
  { key: "objective", label: "Objective" },
  { key: "assessment", label: "Assessment" },
  { key: "plan", label: "Plan" },
  { key: "reason", label: "Reason for admission" },
  { key: "dailyNotes", label: "Daily notes" },
  { key: "observations", label: "Observations" },
  { key: "operativeLog", label: "Operative log" },
  { key: "admissionDiagnosis", label: "Admission diagnosis" },
  { key: "dischargeDiagnosis", label: "Discharge diagnosis" },
  { key: "hospitalCourseNarrative", label: "Hospital course" },
  { key: "dischargeCondition", label: "Discharge condition" },
  { key: "postDischargePlan", label: "Post-discharge plan" },
];

function Vitals({ vitals }: { vitals: Vitals }) {
  const present = VITAL_FIELDS.filter((f) => vitals[f.key] != null);
  if (!present.length) return null;
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
      {present.map((f) => (
        <div key={f.key} className="rounded-lg border border-border bg-surface-2/50 p-2.5">
          <p className="label">{f.label}</p>
          <p className="mt-0.5 font-mono text-sm font-medium text-ink">
            {String(vitals[f.key])}
            {f.unit ? <span className="ml-0.5 text-xs text-ink-faint">{f.unit}</span> : null}
          </p>
        </div>
      ))}
    </div>
  );
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-accent">{children}</p>;
}

export function EmrTimeline({ timeline }: { timeline: EncounterFull[] }) {
  if (timeline.length === 0) {
    return (
      <div className="card p-10 text-center text-sm text-ink-muted">
        No detailed EMR encounters are recorded for this patient.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {timeline.map((e, idx) => (
        <details key={e.eventIndex} open={idx === 0} className="card overflow-hidden">
          <summary className="flex cursor-pointer list-none items-center gap-3 px-5 py-4 hover:bg-surface-2">
            <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-accent/10 text-sm font-semibold text-accent">
              {e.eventIndex}
            </span>
            <div className="min-w-0">
              <p className="font-medium text-ink">
                {e.dateOffset} · {e.setting}
              </p>
              <p className="truncate text-xs text-ink-muted">
                {e.note.noteType} · {e.note.authorName} ({e.note.authorRole})
              </p>
            </div>
            <div className="ml-auto flex shrink-0 gap-1.5">
              <span className="chip">{e.severity}</span>
              <span className="chip">{e.acuity.split(" ")[0]}</span>
            </div>
          </summary>

          <div className="space-y-5 border-t border-border px-5 py-5">
            {e.diagnoses.length > 0 && (
              <div>
                <SectionTitle>Diagnoses</SectionTitle>
                <div className="flex flex-wrap gap-1.5">
                  {e.diagnoses.map((d) => (
                    <span key={d.icd10Code + d.name} className="chip">
                      {d.name}
                      <span className="ml-1 font-mono text-[10px] text-ink-faint">{d.icd10Code}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}

            {e.vitals && (
              <div>
                <SectionTitle>Vitals</SectionTitle>
                <Vitals vitals={e.vitals} />
              </div>
            )}

            <div>
              <SectionTitle>Clinical note</SectionTitle>
              <div className="space-y-3">
                {NOTE_FIELDS.filter((f) => e.note[f.key]).map((f) => (
                  <div key={f.key}>
                    <p className="label mb-0.5">{f.label}</p>
                    <p className="text-sm leading-relaxed text-ink-muted">{e.note[f.key]}</p>
                  </div>
                ))}
              </div>
            </div>

            {e.labResults.length > 0 && (
              <div>
                <SectionTitle>Laboratory</SectionTitle>
                <div className="space-y-3">
                  {e.labResults.map((r, i) => (
                    <div key={i} className="overflow-hidden rounded-lg border border-border">
                      <div className="bg-surface-2 px-3 py-1.5 text-xs font-medium text-ink">
                        {r.panelName} <span className="text-ink-faint">· {r.specimen}</span>
                      </div>
                      <table className="w-full text-sm">
                        <tbody>
                          {r.metrics.map((m, j) => (
                            <tr key={j} className="border-t border-border">
                              <td className="px-3 py-1.5 text-ink-muted">{m.name}</td>
                              <td
                                className={clsx(
                                  "px-3 py-1.5 text-right font-mono font-medium",
                                  m.isAbnormal ? "text-danger" : "text-ink",
                                )}
                              >
                                {m.observedValue}
                              </td>
                              <td className="px-3 py-1.5 text-right font-mono text-xs text-ink-faint">
                                {m.referenceRange}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {e.imagingResults.length > 0 && (
              <div>
                <SectionTitle>Imaging</SectionTitle>
                <div className="space-y-2">
                  {e.imagingResults.map((im, i) => (
                    <div key={i} className="rounded-lg border border-border p-3">
                      <p className="text-sm font-medium text-ink">
                        {im.modality} — {im.anatomicalSite} <span className="text-ink-faint">({im.view})</span>
                      </p>
                      <p className="mt-1 text-sm text-ink-muted">{im.description}</p>
                      <p className="mt-1 text-sm">
                        <span className="label">Impression </span>
                        <span className="text-ink">{im.clinicalImpression}</span>
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {e.medications.length > 0 && (
              <div>
                <SectionTitle>Medications</SectionTitle>
                <ul className="space-y-1">
                  {e.medications.map((m, i) => (
                    <li key={i} className="flex flex-wrap items-baseline gap-x-2 text-sm">
                      <span className="font-medium text-ink">{m.drugName}</span>
                      <span className="font-mono text-xs text-ink-muted">
                        {m.dosage}
                        {m.dosageUnit} · {m.route} · {m.frequency} · {m.duration}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </details>
      ))}
    </div>
  );
}
