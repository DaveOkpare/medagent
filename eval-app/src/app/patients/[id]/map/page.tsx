import Link from "next/link";
import clsx from "clsx";
import { notFound } from "next/navigation";
import { LinkageView } from "@/components/map/linkage-view";
import { PatientMapView } from "@/components/map/patient-map";
import { getCurrentDoctor } from "@/lib/auth";
import { getPatientBundle, patientCitations } from "@/lib/corpus";
import { buildLinkageGraph } from "@/lib/linkage-graph";
import { buildPatientMap } from "@/lib/map-graph";
import { getStore } from "@/lib/server";

const VIEWS = [
  { id: "linkages", label: "Linkages", hint: "Biodata, EMR, labs, chat seeds and rubrics on one time axis" },
  { id: "records", label: "Records & chats", hint: "Visits with their results and the chats that cite them" },
] as const;

export default async function PatientMapPage({ params, searchParams }: { params: Promise<{ id: string }>; searchParams: Promise<{ view?: string }> }) {
  const [{ id }, { view }, doctor] = await Promise.all([params, searchParams, getCurrentDoctor()]);
  const gateway = await getStore();
  const loaded = await getPatientBundle(gateway, id);
  if (!loaded) notFound();
  const conversations = await gateway.select("conversations", { patient_id: id }, { columns: ["session_key"] });
  const conversationKeys = new Set(conversations.map((c) => c.session_key));
  const active = view === "records" ? "records" : "linkages";

  return (
    <div className="space-y-4">
      <nav className="inline-flex overflow-hidden rounded-lg border border-border text-sm" aria-label="Map view">
        {VIEWS.map((option) => (
          <Link key={option.id} href={`/patients/${id}/map?view=${option.id}`} title={option.hint} className={clsx("px-3 py-1.5", active === option.id ? "bg-surface-2 font-medium text-ink" : "text-ink-muted hover:text-ink")}>
            {option.label}
          </Link>
        ))}
      </nav>
      {active === "linkages" ? (
        <LinkageView graph={buildLinkageGraph(loaded.bundle, { conversationKeys, includeEngineerCriteria: doctor?.isEngineer ?? false })} />
      ) : (
        <PatientMapView map={buildPatientMap(loaded.bundle, { citations: await patientCitations(gateway, id), conversationKeys })} />
      )}
    </div>
  );
}
