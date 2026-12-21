import { ClinicalPage } from "@/components/clinical/clinical-page";

export default async function Page({ searchParams }: { searchParams: Promise<Record<string, string | undefined>> }) {
  return <ClinicalPage kind="medication" searchParams={await searchParams} basePath="/prescriptions" />;
}
