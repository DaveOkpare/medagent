import { notFound } from "next/navigation";
import { BiodataPanel } from "@/components/patients/biodata-panel";
import { PatientTabs } from "@/components/patients/patient-tabs";
import { Breadcrumbs } from "@/components/ui";
import { getPatientBundle } from "@/lib/corpus";
import { getStore } from "@/lib/server";

export default async function PatientLayout({ children, params }: { children: React.ReactNode; params: Promise<{ id: string }> }) {
  const { id } = await params;
  const gateway = await getStore();
  const loaded = await getPatientBundle(gateway, id);
  if (!loaded) notFound();
  const { bundle } = loaded;
  const chats = await gateway.count("conversations", { patient_id: id });
  const labs = bundle.encounters.reduce((n, e) => n + (e.lab_results?.length ?? 0), 0);
  const imaging = bundle.encounters.reduce((n, e) => n + (e.imaging_results?.length ?? 0), 0);
  const medications = bundle.encounters.reduce((n, e) => n + (e.medications?.length ?? 0), 0);
  return (
    <div className="mx-auto max-w-[1700px] px-4 py-6 sm:px-6">
      <Breadcrumbs items={[{ label: "Patients", href: "/patients" }, { label: bundle.patient.name }]} />
      <div className="grid gap-6 lg:grid-cols-[300px_minmax(0,1fr)]">
        <BiodataPanel patient={bundle.patient} patientId={id} />
        <div className="min-w-0">
          <PatientTabs
            patientId={id}
            tabs={[
              { segment: "", label: "EMR timeline", count: bundle.encounters.length },
              { segment: "labs", label: "Labs", count: labs },
              { segment: "imaging", label: "Imaging", count: imaging },
              { segment: "prescriptions", label: "Prescriptions", count: medications },
              { segment: "chats", label: "Chats", count: chats },
              { segment: "map", label: "Map" },
            ]}
          />
          {children}
        </div>
      </div>
    </div>
  );
}
