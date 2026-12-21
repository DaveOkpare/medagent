import { ClinicalPage } from "@/components/clinical/clinical-page";

export default async function Page({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<Record<string, string | undefined>>;
}) {
  const { id } = await params;
  return <ClinicalPage kind="medication" patientId={id} searchParams={await searchParams} basePath={`/patients/${id}/prescriptions`} />;
}
