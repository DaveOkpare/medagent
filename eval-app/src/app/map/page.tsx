import { redirect } from "next/navigation";
import { listPatients } from "@/lib/corpus";
import { getStore } from "@/lib/server";

export default async function MapIndexPage() {
  const patients = await listPatients(await getStore());
  redirect(patients.length ? `/patients/${patients[0].patient_id}/map` : "/patients");
}
