/** Labs, imaging studies and prescriptions flattened across encounters, each keeping its encounter as context. */
import type { Encounter, ImagingStudy, LabPanel, Medication } from "./types.ts";

export type ClinicalKind = "lab" | "imaging" | "medication";

export interface ClinicalItemBase {
  patientId: string;
  patientName: string;
  eventIndex: number;
  offsetDays: number | null;
  setting: string;
  diagnoses: string[];
  position: number;
}

export type ClinicalItem =
  | (ClinicalItemBase & { kind: "lab"; panel: LabPanel; abnormal: number })
  | (ClinicalItemBase & { kind: "imaging"; study: ImagingStudy; abnormal: number })
  | (ClinicalItemBase & { kind: "medication"; drug: Medication; abnormal: number });

export interface PatientEncounters {
  patientId: string;
  patientName: string;
  encounters: Encounter[];
}

function base(patient: PatientEncounters, encounter: Encounter, position: number): ClinicalItemBase {
  return {
    patientId: patient.patientId,
    patientName: patient.patientName,
    eventIndex: encounter.event_index,
    offsetDays: encounter.offset_days,
    setting: encounter.metadata.setting ?? "Setting unknown",
    diagnoses: (encounter.metadata.diagnoses ?? []).map((d) => d.name),
    position,
  };
}

export function flattenClinical(patients: PatientEncounters[], kind: ClinicalKind): ClinicalItem[] {
  const items: ClinicalItem[] = [];
  for (const patient of patients) {
    for (const encounter of patient.encounters) {
      if (kind === "lab") {
        (encounter.lab_results ?? []).forEach((panel, i) =>
          items.push({ ...base(patient, encounter, i), kind, panel, abnormal: panel.metrics.filter((m) => m.is_abnormal).length }),
        );
      } else if (kind === "imaging") {
        (encounter.imaging_results ?? []).forEach((study, i) => items.push({ ...base(patient, encounter, i), kind, study, abnormal: 0 }));
      } else {
        (encounter.medications ?? []).forEach((drug, i) => items.push({ ...base(patient, encounter, i), kind, drug, abnormal: 0 }));
      }
    }
  }
  return items.sort((a, b) => (a.patientId.localeCompare(b.patientId)) || (a.offsetDays ?? 0) - (b.offsetDays ?? 0) || a.position - b.position);
}

export function itemText(item: ClinicalItem): string {
  const common = `${item.patientName} ${item.setting} ${item.diagnoses.join(" ")}`;
  if (item.kind === "lab") return `${common} ${item.panel.panel_name} ${item.panel.metrics.map((m) => m.name).join(" ")}`;
  if (item.kind === "imaging") return `${common} ${item.study.modality ?? ""} ${item.study.anatomical_site ?? ""} ${item.study.description ?? ""}`;
  return `${common} ${item.drug.drug_name} ${item.drug.route ?? ""} ${item.drug.frequency ?? ""}`;
}

export interface ClinicalFilter {
  query: string;
  abnormalOnly: boolean;
}

export function filterClinical(items: ClinicalItem[], { query, abnormalOnly }: ClinicalFilter): ClinicalItem[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return items.filter((item) => {
    if (abnormalOnly && item.abnormal === 0) return false;
    const text = itemText(item).toLowerCase();
    return words.every((word) => text.includes(word));
  });
}
