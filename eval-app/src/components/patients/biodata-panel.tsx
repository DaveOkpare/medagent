import { BadgeCheck, Languages, MapPin, ShieldCheck, Smartphone, UserRound } from "lucide-react";
import { Avatar, Pill } from "@/components/ui";
import type { PatientBiodata } from "@/lib/types";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  if (children === null || children === undefined || children === "") return null;
  return (
    <div className="flex justify-between gap-3 py-1 text-[13px]">
      <dt className="shrink-0 text-ink-muted">{label}</dt>
      <dd className="text-right text-ink">{children}</dd>
    </div>
  );
}

function text(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  return Array.isArray(value) ? value.join(", ") : String(value);
}

/** The patient's biodata, shown beside every record so a doctor reads each one in context. */
export function BiodataPanel({ patient, patientId }: { patient: PatientBiodata; patientId: string }) {
  const social = (patient.sociocultural ?? {}) as Record<string, unknown>;
  const digital = (social.digital_access ?? {}) as Record<string, unknown>;
  const conditions = patient.medical_conditions ?? [];
  return (
    <aside className="card sticky top-[4.5rem] max-h-[calc(100vh-6rem)] overflow-y-auto p-4" aria-label="Patient biodata">
      <div className="flex items-center gap-3">
        <Avatar name={patient.name} className="h-11 w-11 text-sm" />
        <div className="min-w-0">
          <div className="truncate font-semibold text-ink">{patient.name}</div>
          <div className="font-mono text-xs text-ink-muted">{patientId}</div>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5">
        <Pill tone="accent">
          {patient.age} y · {patient.sex === "F" ? "Female" : "Male"}
        </Pill>
        {patient.tier && <Pill>{String(patient.tier).split(":")[0]}</Pill>}
        {patient.has_disability === true && <Pill tone="warn">Disability</Pill>}
        {patient.has_insurance === false && <Pill tone="warn">Uninsured</Pill>}
      </div>

      <h3 className="label mb-1 mt-4 flex items-center gap-1.5">
        <BadgeCheck className="h-3.5 w-3.5" /> Long-term conditions
      </h3>
      {conditions.length === 0 ? (
        <p className="text-[13px] text-ink-muted">None recorded</p>
      ) : (
        <ul className="space-y-1">
          {conditions.map((condition) => (
            <li key={condition} className="rounded-md bg-surface-2 px-2 py-1 text-[13px] text-ink">
              {condition}
            </li>
          ))}
        </ul>
      )}

      <h3 className="label mb-1 mt-4 flex items-center gap-1.5">
        <UserRound className="h-3.5 w-3.5" /> About
      </h3>
      <dl>
        <Row label="Nationality">{text(patient.nationality)}</Row>
        <Row label="Occupation">{text(patient.occupation)}</Row>
        <Row label="Marital status">{text(patient.marital_status)}</Row>
        <Row label="Weight / height">
          {patient.weight_kg ? `${patient.weight_kg} kg` : null}
          {patient.weight_kg && patient.height_cm ? " · " : ""}
          {patient.height_cm ? `${patient.height_cm} cm` : null}
        </Row>
        <Row label="Pregnancy">{patient.pregnancy_status && patient.pregnancy_status !== "Not applicable" ? patient.pregnancy_status : null}</Row>
      </dl>

      <h3 className="label mb-1 mt-4 flex items-center gap-1.5">
        <Languages className="h-3.5 w-3.5" /> Talks like
      </h3>
      <dl>
        <Row label="Languages">{text(patient.language)}</Row>
        <Row label="Health literacy">{text(patient.health_literacy)?.replace(/\s*\(.*\)/, "")}</Row>
        <Row label="Disposition">{text(patient.disposition)}</Row>
        <Row label="Consults">{text(patient.proxy_details) ?? text(patient.consultation_type)}</Row>
      </dl>

      <h3 className="label mb-1 mt-4 flex items-center gap-1.5">
        <MapPin className="h-3.5 w-3.5" /> Living situation
      </h3>
      <dl>
        <Row label="Residence">{text(social.residence_type)}</Row>
        <Row label="Nearest facility">{typeof social.distance_to_nearest_facility_km === "number" ? `${social.distance_to_nearest_facility_km} km` : null}</Row>
        <Row label="Income">{text(social.socioeconomic_status)}</Row>
        <Row label="Education">{text(social.education_level)}</Row>
        <Row label="Household">{text(social.household_structure)}</Row>
        <Row label="Traditional medicine">{text(social.traditional_medicine_use)}</Row>
      </dl>

      <h3 className="label mb-1 mt-4 flex items-center gap-1.5">
        <Smartphone className="h-3.5 w-3.5" /> Digital access
      </h3>
      <dl>
        <Row label="Device">{text(digital.device_type)}</Row>
        <Row label="Connection">{text(digital.connectivity_quality)}</Row>
        <Row label="Data-cost sensitive">{digital.data_cost_sensitivity === true ? "Yes" : digital.data_cost_sensitivity === false ? "No" : null}</Row>
      </dl>
      <p className="mt-3 flex items-center gap-1.5 text-[11px] text-ink-faint">
        <ShieldCheck className="h-3 w-3" /> Biodata is context; correct the EMR records, not this panel.
      </p>
    </aside>
  );
}
