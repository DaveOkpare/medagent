import { PatientMapView } from "@/components/map/patient-map";
import { getPatientBundle, patientCitations } from "@/lib/corpus";
import { buildPatientMap } from "@/lib/map-graph";
import { getStore } from "@/lib/server";
import { notFound } from "next/navigation";

export default async function PatientMapPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const gateway = await getStore();
  const loaded = await getPatientBundle(gateway, id);
  if (!loaded) notFound();
  const [citations, conversations] = await Promise.all([patientCitations(gateway, id), gateway.select("conversations", { patient_id: id })]);
  const map = buildPatientMap(loaded.bundle, { citations, conversationKeys: new Set(conversations.map((c) => c.session_key)) });
  return <PatientMapView map={map} />;
}
