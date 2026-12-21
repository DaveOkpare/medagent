import { PatientsTable } from "@/components/patients/patients-table";
import { PageHeader } from "@/components/ui";
import { listPatients } from "@/lib/corpus";
import { getStore } from "@/lib/server";
import { validationProgress } from "@/lib/validation-service";

export default async function PatientsPage() {
  const gateway = await getStore();
  const [patients, progress] = await Promise.all([listPatients(gateway), validationProgress(gateway)]);
  const rows = patients.map((p) => ({
    id: p.patient_id,
    name: p.name,
    age: p.age,
    sex: p.sex,
    nationality: p.nationality,
    tier: p.tier,
    encounters: p.encounter_count,
    chats: p.conversation_count,
    validated: progress.get(p.patient_id)?.validated ?? 0,
    flagged: progress.get(p.patient_id)?.withIssues ?? 0,
  }));
  return (
    <div className="mx-auto max-w-[1300px] px-4 py-6 sm:px-6">
      <PageHeader title="Patients" subtitle="Each patient is one record: biodata, encounters with their labs, imaging and prescriptions, and the chats that cite them." />
      <PatientsTable rows={rows} />
    </div>
  );
}
