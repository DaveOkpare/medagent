import { notFound } from "next/navigation";
import { getReviewBundle } from "@/lib/repo";
import { ReviewWorkspace } from "@/components/review/workspace";

export const dynamic = "force-dynamic";

export default async function ReviewPage({
  params,
}: {
  params: Promise<{ sessionId: string }>;
}) {
  const { sessionId } = await params;
  const bundle = await getReviewBundle(sessionId);
  if (!bundle) notFound();
  return <ReviewWorkspace bundle={bundle} />;
}
