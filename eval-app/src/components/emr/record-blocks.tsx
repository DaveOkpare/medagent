import { AlertTriangle } from "lucide-react";
import clsx from "clsx";
import { CitedBy } from "./cited-by";
import { EditableValue, type EditTarget } from "./editable-value";
import { ValidationControl } from "./validation-control";
import { Pill } from "@/components/ui";
import type { Citation } from "@/lib/citations";
import type { FieldEdit } from "@/lib/edit-overlay";
import { itemAnchor } from "@/lib/documents";
import type { RecordValidation } from "@/lib/validation-service";
import type { Encounter, ImagingStudy, LabPanel, Medication } from "@/lib/types";

export interface BlockContext {
  patientId: string;
  encounterKey: string;
  edits: Record<string, FieldEdit>;
  validations: Record<string, RecordValidation>;
  citations: Citation[];
}

function target(context: BlockContext, field: string): EditTarget {
  return { entityType: "encounter", entityKey: context.encounterKey, field };
}

export function Editable({ context, field, value, multiline, label }: { context: BlockContext; field: string; value: string | number | null | undefined; multiline?: boolean; label?: string }) {
  return <EditableValue target={target(context, field)} value={value} edit={context.edits[field]} multiline={multiline} label={label} />;
}

function Panel({ id, title, subtitle, right, children }: { id: string; title: React.ReactNode; subtitle?: React.ReactNode; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section id={id} className="card">
      <header className="flex flex-wrap items-start justify-between gap-2 rounded-t-xl border-b border-border bg-surface-2/50 px-4 py-3">
        <div className="min-w-0">
          <h3 className="font-semibold text-ink">{title}</h3>
          {subtitle && <div className="mt-0.5 text-xs text-ink-muted">{subtitle}</div>}
        </div>
        {right}
      </header>
      <div className="p-4">{children}</div>
    </section>
  );
}

export function LabPanelBlock({ panel, position, context, eventIndex }: { panel: LabPanel; position: number; context: BlockContext; eventIndex: number }) {
  const base = `lab_results.${position}`;
  const key = `${context.patientId}:${eventIndex}:lab:${position}`;
  const abnormal = panel.metrics.filter((m) => m.is_abnormal).length;
  const cited = context.citations.filter((c) => c.kind === "lab" && c.position === position);
  return (
    <Panel
      id={itemAnchor("lab", position)}
      title={
        <span className="flex items-center gap-2">
          {panel.panel_name}
          {abnormal > 0 && <Pill tone="warn"><AlertTriangle className="h-3 w-3" />{abnormal} abnormal</Pill>}
        </span>
      }
      subtitle={[panel.specimen, panel.day ? `day ${panel.day}` : null, panel.indication].filter(Boolean).join(" · ")}
      right={<ValidationControl entityType="lab" entityKey={key} summary={context.validations[`lab|${key}`]} compact />}
    >
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-wide text-ink-faint">
            <th className="pb-1 font-semibold">Test</th>
            <th className="pb-1 font-semibold">Result</th>
            <th className="pb-1 font-semibold">Reference</th>
          </tr>
        </thead>
        <tbody>
          {panel.metrics.map((metric, row) => (
            <tr key={`${metric.name}-${row}`} className={clsx("border-t border-border", metric.is_abnormal && "bg-warn/8")}>
              <td className="py-1.5 pr-3 text-ink">{metric.name}</td>
              <td className={clsx("py-1.5 pr-3 tabular-nums", metric.is_abnormal ? "font-semibold text-warn" : "text-ink")}>
                <Editable context={context} field={`${base}.metrics.${row}.observed_value`} value={metric.observed_value as string | number} label={metric.name} />
              </td>
              <td className="py-1.5 text-ink-muted">
                <Editable context={context} field={`${base}.metrics.${row}.reference_range`} value={metric.reference_range} label={`${metric.name} reference`} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {cited.length > 0 && <div className="mt-3"><CitedBy citations={cited} /></div>}
    </Panel>
  );
}

export function ImagingBlock({ study, position, context, eventIndex }: { study: ImagingStudy; position: number; context: BlockContext; eventIndex: number }) {
  const base = `imaging_results.${position}`;
  const key = `${context.patientId}:${eventIndex}:imaging:${position}`;
  const cited = context.citations.filter((c) => c.kind === "imaging" && c.position === position);
  return (
    <Panel
      id={itemAnchor("imaging", position)}
      title={`${study.modality ?? "Imaging"}${study.anatomical_site ? ` — ${study.anatomical_site}` : ""}`}
      subtitle={[study.view, study.day ? `day ${study.day}` : null, study.indication].filter(Boolean).join(" · ")}
      right={<ValidationControl entityType="imaging" entityKey={key} summary={context.validations[`imaging|${key}`]} compact />}
    >
      <dl className="kv">
        <dt>Findings</dt>
        <dd><Editable context={context} field={`${base}.description`} value={study.description} multiline label="Findings" /></dd>
        <dt>Impression</dt>
        <dd><Editable context={context} field={`${base}.clinical_impression`} value={study.clinical_impression} multiline label="Impression" /></dd>
      </dl>
      {cited.length > 0 && <CitedBy citations={cited} />}
    </Panel>
  );
}

const MEDICATION_FIELDS: [keyof Medication & string, string][] = [
  ["dosage", "Dose"],
  ["dosage_unit", "Unit"],
  ["route", "Route"],
  ["frequency", "Frequency"],
  ["duration", "Duration"],
];

export function MedicationBlock({ drug, position, context, eventIndex }: { drug: Medication; position: number; context: BlockContext; eventIndex: number }) {
  const base = `medications.${position}`;
  const key = `${context.patientId}:${eventIndex}:medication:${position}`;
  const cited = context.citations.filter((c) => c.kind === "medication" && c.position === position);
  return (
    <Panel
      id={itemAnchor("medication", position)}
      title={<Editable context={context} field={`${base}.drug_name`} value={drug.drug_name} label="Drug name" />}
      right={<ValidationControl entityType="medication" entityKey={key} summary={context.validations[`medication|${key}`]} compact />}
    >
      <dl className="kv grid grid-cols-2 gap-x-6 sm:grid-cols-5">
        {MEDICATION_FIELDS.map(([field, label]) => (
          <div key={field}>
            <dt>{label}</dt>
            <dd>
              <Editable context={context} field={`${base}.${field}`} value={drug[field] as string | number | undefined} label={label} />
            </dd>
          </div>
        ))}
      </dl>
      {cited.length > 0 && <CitedBy citations={cited} />}
    </Panel>
  );
}

const VITAL_LABELS: Record<string, string> = {
  BP: "Blood pressure",
  PR: "Pulse",
  Temp_celsius: "Temp °C",
  RR: "Resp. rate",
  oxygen_saturation_pct: "SpO₂ %",
  weight_kg: "Weight kg",
  height_cm: "Height cm",
  muac_cm: "MUAC cm",
  head_cm: "Head cm",
};

export function VitalsBlock({ encounter, context }: { encounter: Encounter; context: BlockContext }) {
  const entries = Object.entries(encounter.vitals ?? {}).filter(([, value]) => value !== null && value !== undefined);
  if (entries.length === 0) return null;
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
      {entries.map(([name, value]) => (
        <div key={name} className="rounded-lg border border-border bg-surface px-3 py-2">
          <div className="text-[11px] font-semibold uppercase tracking-wide text-ink-faint">{VITAL_LABELS[name] ?? name}</div>
          <div className="mt-0.5 text-base font-semibold tabular-nums text-ink">
            <Editable context={context} field={`vitals.${name}`} value={value as string | number} label={VITAL_LABELS[name] ?? name} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function NoteBlock({ encounter, context }: { encounter: Encounter; context: BlockContext }) {
  const note = encounter.note;
  if (!note) return null;
  const sections = typeof note.note === "string" ? [["", note.note] as const] : Object.entries(note.note ?? {});
  const author = note.author_role;
  return (
    <Panel
      id="note"
      title={note.note_type ?? "Clinical note"}
      subtitle={author ? [author.name, author.specialty, author.facility_tier].filter(Boolean).join(" · ") : undefined}
      right={<ValidationControl entityType="encounter" entityKey={context.encounterKey} summary={context.validations[`encounter|${context.encounterKey}`]} />}
    >
      <div className="space-y-4">
        {sections.map(([name, text]) => (
          <div key={name}>
            {name && <div className="label mb-1">{name.replace(/_/g, " ")}</div>}
            <div className="text-sm leading-relaxed text-ink">
              <Editable context={context} field={typeof note.note === "string" ? "note.note" : `note.note.${name}`} value={text} multiline label={name || "Note"} />
            </div>
          </div>
        ))}
      </div>
    </Panel>
  );
}

export function ObservationTables({ encounter }: { encounter: Encounter }) {
  const chart = (encounter.observation_chart as { day?: number; clock_time?: string; vitals?: Record<string, number | string>; early_warning_score?: number; nursing_note?: string }[] | undefined) ?? [];
  const fluid = (encounter.fluid_balance as { day?: number; oral_intake_ml?: number; intravenous_intake_ml?: number; urine_output_ml?: number; balance_ml?: number; notes?: string }[] | undefined) ?? [];
  if (chart.length === 0 && fluid.length === 0) return null;
  return (
    <details className="card group">
      <summary className="cursor-pointer select-none px-4 py-3 font-semibold text-ink">
        Inpatient charts <span className="font-normal text-ink-muted">· {chart.length} observations, {fluid.length} fluid days (read only)</span>
      </summary>
      <div className="space-y-4 overflow-x-auto px-4 pb-4">
        {chart.length > 0 && (
          <table className="w-full text-xs">
            <thead><tr className="text-left text-ink-faint"><th>Day</th><th>Time</th><th>BP</th><th>Pulse</th><th>Temp</th><th>SpO₂</th><th>EWS</th><th>Nursing note</th></tr></thead>
            <tbody>
              {chart.map((row, i) => (
                <tr key={i} className="border-t border-border">
                  <td className="py-1">{row.day}</td><td>{row.clock_time}</td><td>{row.vitals?.BP}</td><td>{row.vitals?.PR}</td><td>{row.vitals?.Temp_celsius}</td><td>{row.vitals?.oxygen_saturation_pct}</td><td>{row.early_warning_score}</td><td className="text-ink-muted">{row.nursing_note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {fluid.length > 0 && (
          <table className="w-full text-xs">
            <thead><tr className="text-left text-ink-faint"><th>Day</th><th>Oral ml</th><th>IV ml</th><th>Urine ml</th><th>Balance ml</th><th>Notes</th></tr></thead>
            <tbody>
              {fluid.map((row, i) => (
                <tr key={i} className="border-t border-border">
                  <td className="py-1">{row.day}</td><td>{row.oral_intake_ml}</td><td>{row.intravenous_intake_ml}</td><td>{row.urine_output_ml}</td><td>{row.balance_ml}</td><td className="text-ink-muted">{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </details>
  );
}
