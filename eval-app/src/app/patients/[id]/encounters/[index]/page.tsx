import Link from "next/link";
import { notFound } from "next/navigation";
import { ChevronLeft, ChevronRight, History } from "lucide-react";
import { EncounterHotkeys } from "@/components/emr/encounter-hotkeys";
import { CitedBy } from "@/components/emr/cited-by";
import { Editable, ImagingBlock, LabPanelBlock, MedicationBlock, NoteBlock, ObservationTables, VitalsBlock, type BlockContext } from "@/components/emr/record-blocks";
import { Pill } from "@/components/ui";
import { citationsFor } from "@/lib/citations";
import { getCurrentDoctor } from "@/lib/auth";
import { getPatientBundle, patientCitations } from "@/lib/corpus";
import { encounterPath } from "@/lib/documents";
import { agoLabel, formatDateTime, severityTone } from "@/lib/format";
import { getStore } from "@/lib/server";
import { validationsForPatient } from "@/lib/validation-service";

export default async function EncounterPage({ params }: { params: Promise<{ id: string; index: string }> }) {
  const { id, index } = await params;
  const [gateway, doctor] = await Promise.all([getStore(), getCurrentDoctor()]);
  const loaded = await getPatientBundle(gateway, id);
  if (!loaded || !doctor) notFound();
  const encounters = loaded.bundle.encounters;
  const position = encounters.findIndex((e) => String(e.event_index) === index);
  if (position < 0) notFound();
  const encounter = encounters[position];
  const [allCitations, validations, history] = await Promise.all([
    patientCitations(gateway, id),
    validationsForPatient(gateway, id, doctor.id),
    gateway.select("record_edits", { scope: id, entity_type: "encounter", entity_key: `${id}:${encounter.event_index}` }, { orderBy: [["created_at", "desc"]] }),
  ]);
  const citations = citationsFor(allCitations, encounter.event_index, "encounter").filter((c) => c.eventIndex === encounter.event_index);
  const context: BlockContext = {
    patientId: id,
    encounterKey: `${id}:${encounter.event_index}`,
    edits: loaded.edits.get(encounter.event_index) ?? {},
    validations,
    citations,
  };
  const previous = encounters[position - 1];
  const next = encounters[position + 1];
  const diagnoses = encounter.metadata.diagnoses ?? [];

  return (
    <div className="space-y-5">
      <EncounterHotkeys previousHref={previous ? encounterPath(id, previous.event_index) : null} nextHref={next ? encounterPath(id, next.event_index) : null} />
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-xl font-semibold text-ink">Visit {encounter.event_index}</h2>
            <span className="text-sm text-ink-muted">{agoLabel(encounter.offset_days)}</span>
            <Pill>{encounter.metadata.setting ?? "Setting unknown"}</Pill>
            {encounter.metadata.severity && <Pill tone={severityTone(encounter.metadata.severity)}>{encounter.metadata.severity}</Pill>}
            {encounter.metadata.acuity && <Pill>{encounter.metadata.acuity}</Pill>}
          </div>
          {encounter.metadata.linked_condition && <p className="mt-1 text-sm text-ink-muted">About: {encounter.metadata.linked_condition}</p>}
        </div>
        <div className="flex items-center gap-1.5">
          {previous ? (
            <Link href={encounterPath(id, previous.event_index)} className="btn-ghost h-8 px-2.5 text-xs" title="Previous encounter ([)"><ChevronLeft className="h-4 w-4" />Visit {previous.event_index}</Link>
          ) : <span className="btn-ghost h-8 px-2.5 text-xs opacity-40"><ChevronLeft className="h-4 w-4" />Start</span>}
          <span className="text-xs tabular-nums text-ink-faint">{position + 1} / {encounters.length}</span>
          {next ? (
            <Link href={encounterPath(id, next.event_index)} className="btn-ghost h-8 px-2.5 text-xs" title="Next encounter (])">Visit {next.event_index}<ChevronRight className="h-4 w-4" /></Link>
          ) : <span className="btn-ghost h-8 px-2.5 text-xs opacity-40">End<ChevronRight className="h-4 w-4" /></span>}
        </div>
      </div>

      <section className="card p-4">
        <h3 className="label mb-2">Diagnoses</h3>
        <ul className="flex flex-wrap gap-2">
          {diagnoses.map((diagnosis, i) => (
            <li key={i} className="rounded-lg border border-border bg-surface-2 px-3 py-1.5 text-sm">
              <Editable context={context} field={`metadata.diagnoses.${i}.name`} value={diagnosis.name} label="Diagnosis" />
              {diagnosis.icd10_code && <span className="ml-2 font-mono text-xs text-ink-muted">{diagnosis.icd10_code}</span>}
            </li>
          ))}
          {diagnoses.length === 0 && <li className="text-sm text-ink-muted">None recorded</li>}
        </ul>
        {citations.length > 0 && <div className="mt-3"><CitedBy citations={citations} /></div>}
      </section>

      <VitalsBlock encounter={encounter} context={context} />
      <NoteBlock encounter={encounter} context={context} />

      {(encounter.lab_results?.length ?? 0) > 0 && (
        <div className="space-y-3">
          <h3 className="section-title">Laboratory ({encounter.lab_results?.length})</h3>
          {encounter.lab_results?.map((panel, i) => <LabPanelBlock key={i} panel={panel} position={i} context={context} eventIndex={encounter.event_index} />)}
        </div>
      )}
      {(encounter.imaging_results?.length ?? 0) > 0 && (
        <div className="space-y-3">
          <h3 className="section-title">Imaging ({encounter.imaging_results?.length})</h3>
          {encounter.imaging_results?.map((study, i) => <ImagingBlock key={i} study={study} position={i} context={context} eventIndex={encounter.event_index} />)}
        </div>
      )}
      {(encounter.medications?.length ?? 0) > 0 && (
        <div className="space-y-3">
          <h3 className="section-title">Prescriptions ({encounter.medications?.length})</h3>
          {encounter.medications?.map((drug, i) => <MedicationBlock key={i} drug={drug} position={i} context={context} eventIndex={encounter.event_index} />)}
        </div>
      )}
      <ObservationTables encounter={encounter} />

      <section className="card p-4">
        <h3 className="section-title mb-2 flex items-center gap-2"><History className="h-4 w-4" />Corrections on this visit</h3>
        {history.length === 0 ? (
          <p className="text-sm text-ink-muted">No corrections. Hover over any value and use the pencil to fix an error; the original is always kept.</p>
        ) : (
          <ul className="divide-y divide-border">
            {history.map((edit) => (
              <li key={edit.id} className="py-2 text-sm">
                <div className="flex flex-wrap items-center gap-2 text-xs text-ink-muted">
                  <span className="font-mono">{edit.field}</span>·<span className="font-mono">{edit.rater_id}</span>·{formatDateTime(edit.created_at)}
                </div>
                <div className="mt-0.5"><span className="text-ink-muted line-through">{String(edit.original)}</span> <span className="text-ink-faint">→</span> <span className="text-ink">{String(edit.edited)}</span></div>
                <div className="text-xs text-ink-muted">“{edit.reason}”</div>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
