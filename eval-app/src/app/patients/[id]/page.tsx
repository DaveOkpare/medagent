import Link from "next/link";
import { ArrowRight, FlaskConical, MessageSquareText, Pill as PillIcon, ScanLine } from "lucide-react";
import { CitedBy } from "@/components/emr/cited-by";
import { Pill, ProgressBar } from "@/components/ui";
import { citationsFor } from "@/lib/citations";
import { getPatientBundle, patientCitations } from "@/lib/corpus";
import { getCurrentDoctor } from "@/lib/auth";
import { encounterPath } from "@/lib/documents";
import { agoLabel, severityTone } from "@/lib/format";
import { getStore } from "@/lib/server";
import { validationsForPatient } from "@/lib/validation-service";

export default async function PatientTimelinePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const [gateway, doctor] = await Promise.all([getStore(), getCurrentDoctor()]);
  const loaded = await getPatientBundle(gateway, id);
  if (!loaded || !doctor) return null;
  const [citations, validations] = await Promise.all([patientCitations(gateway, id), validationsForPatient(gateway, id, doctor.id)]);
  const { encounters } = loaded.bundle;
  const checked = encounters.filter((e) => (validations[`encounter|${id}:${e.event_index}`]?.valid ?? 0) > 0).length;
  const flagged = encounters.filter((e) => (validations[`encounter|${id}:${e.event_index}`]?.issue ?? 0) > 0).length;

  return (
    <div>
      <div className="card mb-5 flex flex-wrap items-center gap-4 p-4">
        <div className="min-w-[200px] flex-1">
          <div className="flex items-baseline justify-between text-sm">
            <span className="font-medium text-ink">EMR validation</span>
            <span className="tabular-nums text-ink-muted">
              {checked} of {encounters.length} encounters checked
            </span>
          </div>
          <div className="mt-2">
            <ProgressBar value={checked} max={encounters.length} tone="ok" label="Encounters validated" />
          </div>
        </div>
        {flagged > 0 && <Pill tone="danger">{flagged} flagged</Pill>}
        <p className="text-xs text-ink-muted">Open an encounter to read, correct and validate its note, labs, imaging and prescriptions.</p>
      </div>

      <ol className="relative space-y-3 border-l-2 border-border pl-6">
        {encounters.map((encounter) => {
          const key = `encounter|${id}:${encounter.event_index}`;
          const verdict = validations[key];
          const cited = citationsFor(citations, encounter.event_index, "encounter");
          const diagnoses = encounter.metadata.diagnoses ?? [];
          const abnormal = (encounter.lab_results ?? []).reduce((n, p) => n + p.metrics.filter((m) => m.is_abnormal).length, 0);
          return (
            <li key={encounter.event_index} className="relative">
              <span className={`absolute -left-[31px] top-5 h-3 w-3 rounded-full border-2 border-canvas ${verdict?.issue ? "bg-danger" : verdict?.valid ? "bg-ok" : "bg-ink-faint"}`} />
              <Link href={encounterPath(id, encounter.event_index)} className="card group block p-4 transition hover:border-accent/50 hover:shadow-lift">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-ink">Visit {encounter.event_index}</span>
                  <span className="text-sm text-ink-muted">{agoLabel(encounter.offset_days)}</span>
                  <Pill>{encounter.metadata.setting ?? "Setting unknown"}</Pill>
                  {encounter.metadata.severity && <Pill tone={severityTone(encounter.metadata.severity)}>{encounter.metadata.severity}</Pill>}
                  <span className="ml-auto flex items-center gap-1.5">
                    {verdict?.valid ? <Pill tone="ok">Valid · {verdict.valid}</Pill> : null}
                    {verdict?.issue ? <Pill tone="danger">Issue · {verdict.issue}</Pill> : null}
                    {!verdict && <Pill>Not yet checked</Pill>}
                    <ArrowRight className="h-4 w-4 text-ink-faint transition group-hover:translate-x-0.5 group-hover:text-accent" />
                  </span>
                </div>
                <p className="mt-1.5 text-sm text-ink">{diagnoses.map((d) => d.name).join(" · ") || encounter.metadata.linked_condition || "No diagnosis recorded"}</p>
                <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-ink-muted">
                  <span className="inline-flex items-center gap-1"><FlaskConical className="h-3.5 w-3.5" />{encounter.lab_results?.length ?? 0} labs{abnormal > 0 && <span className="text-warn">· {abnormal} abnormal</span>}</span>
                  <span className="inline-flex items-center gap-1"><ScanLine className="h-3.5 w-3.5" />{encounter.imaging_results?.length ?? 0} imaging</span>
                  <span className="inline-flex items-center gap-1"><PillIcon className="h-3.5 w-3.5" />{encounter.medications?.length ?? 0} prescriptions</span>
                  {cited.length > 0 && <span className="inline-flex items-center gap-1 text-accent"><MessageSquareText className="h-3.5 w-3.5" />cited in {new Set(cited.map((c) => c.sessionKey)).size} chat(s)</span>}
                </div>
              </Link>
              {cited.length > 0 && <div className="mt-1 pl-1"><CitedBy citations={cited} /></div>}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
