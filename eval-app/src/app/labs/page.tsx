import { ClinicalPage } from "@/components/clinical/clinical-page";

export default async function Page({ searchParams }: { searchParams: Promise<Record<string, string | undefined>> }) {
  return <ClinicalPage kind="lab" searchParams={await searchParams} basePath="/labs" />;
}
