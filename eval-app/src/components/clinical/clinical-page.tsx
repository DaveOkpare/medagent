import Link from "next/link";
import { Search } from "lucide-react";
import { ClinicalList } from "./clinical-list";
import { EmptyState, PageHeader } from "@/components/ui";
import { filterClinical, flattenClinical, type ClinicalKind } from "@/lib/clinical-items";
import { listPatients } from "@/lib/corpus";
import { getStore } from "@/lib/server";

const PAGE_SIZE = 40;
const ALL_PATIENTS_LIMIT = 30;

const COPY: Record<ClinicalKind, { title: string; subtitle: string; abnormalLabel: string | null }> = {
  lab: { title: "Laboratory results", subtitle: "Every panel, with its visit as context. Open one to read the full panel and correct a value.", abnormalLabel: "Abnormal only" },
  imaging: { title: "Imaging", subtitle: "Studies and their reports, each with the visit it was ordered in.", abnormalLabel: null },
  medication: { title: "Prescriptions", subtitle: "Every drug order with dose, route and frequency, beside the visit and diagnoses that prompted it.", abnormalLabel: null },
};

export interface ClinicalPageProps {
  kind: ClinicalKind;
  /** Set on a patient's own tab; omitted on the cross-patient page. */
  patientId?: string;
  searchParams: { q?: string; abnormal?: string; patient?: string; page?: string };
  basePath: string;
}

export async function ClinicalPage({ kind, patientId, searchParams, basePath }: ClinicalPageProps) {
  const gateway = await getStore();
  const patients = await listPatients(gateway);
  const chosen = patientId ?? (searchParams.patient || undefined);
  const scope = chosen ? patients.filter((p) => p.patient_id === chosen) : patients;
  const tooMany = !chosen && scope.length > ALL_PATIENTS_LIMIT;
  const selected = tooMany ? [] : scope;
  const rows = selected.length
    ? await gateway.select("encounters", { patient_id: selected.map((p) => p.patient_id) }, { orderBy: [["patient_id", "asc"], ["event_index", "asc"]] })
    : [];
  const flattened = flattenClinical(
    selected.map((p) => ({
      patientId: p.patient_id,
      patientName: p.name,
      encounters: rows.filter((r) => r.patient_id === p.patient_id).map((r) => r.data as never),
    })),
    kind,
  );
  const items = filterClinical(flattened, { query: searchParams.q ?? "", abnormalOnly: searchParams.abnormal === "1" });
  const page = Math.max(1, Number(searchParams.page) || 1);
  const shown = items.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
  const copy = COPY[kind];
  const link = (p: number) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(searchParams)) if (v && k !== "page") q.set(k, v);
    if (p > 1) q.set("page", String(p));
    return `${basePath}${q.size ? `?${q}` : ""}`;
  };

  return (
    <div className={patientId ? "" : "mx-auto max-w-[1100px] px-4 py-6 sm:px-6"}>
      {!patientId && <PageHeader title={copy.title} subtitle={copy.subtitle} />}
      <form method="get" action={basePath} className="mb-4 flex flex-wrap items-center gap-2">
        <div className="relative min-w-[220px] flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-faint" />
          <input name="q" defaultValue={searchParams.q ?? ""} placeholder="Filter by name, drug, diagnosis, setting…" className="field pl-9" />
        </div>
        {!patientId && (
          <select name="patient" defaultValue={chosen ?? ""} className="field w-auto">
            <option value="">All patients</option>
            {patients.map((p) => <option key={p.patient_id} value={p.patient_id}>{p.name} ({p.patient_id})</option>)}
          </select>
        )}
        {copy.abnormalLabel && (
          <label className="flex items-center gap-2 text-sm text-ink-muted">
            <input type="checkbox" name="abnormal" value="1" defaultChecked={searchParams.abnormal === "1"} className="h-4 w-4 accent-[rgb(var(--accent))]" />
            {copy.abnormalLabel}
          </label>
        )}
        <button className="btn-primary h-9">Apply</button>
      </form>
      {tooMany ? (
        <EmptyState title="Choose a patient">This cohort is large; pick a patient above to list their {copy.title.toLowerCase()}.</EmptyState>
      ) : items.length === 0 ? (
        <EmptyState title="Nothing matches">Try fewer words or clear the filters.</EmptyState>
      ) : (
        <>
          <p className="mb-2 text-xs text-ink-muted">{items.length} found</p>
          <ClinicalList items={shown} showPatient={!patientId} />
          {pages > 1 && (
            <div className="mt-4 flex items-center justify-center gap-3 text-sm">
              {page > 1 ? <Link href={link(page - 1)} className="btn-ghost h-8">Previous</Link> : <span />}
              <span className="text-ink-muted">Page {page} of {pages}</span>
              {page < pages ? <Link href={link(page + 1)} className="btn-ghost h-8">Next</Link> : <span />}
            </div>
          )}
        </>
      )}
    </div>
  );
}
