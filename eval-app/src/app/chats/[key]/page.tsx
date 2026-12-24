import { notFound } from "next/navigation";
import { ChatWorkspace } from "@/components/chat/workspace";
import { getCurrentDoctor } from "@/lib/auth";
import { citationsOf } from "@/lib/citations";
import { getConversation, getPatientBundle, listConversationSummaries } from "@/lib/corpus";
import { getReviewState } from "@/lib/review-service";
import { getStore } from "@/lib/server";

export default async function ChatPage({ params, searchParams }: { params: Promise<{ key: string }>; searchParams: Promise<{ turn?: string }> }) {
  const [{ key }, { turn }, doctor, gateway] = await Promise.all([params, searchParams, getCurrentDoctor(), getStore()]);
  if (!doctor) notFound();
  const view = await getConversation(gateway, key, doctor.isEngineer);
  if (!view) notFound();
  const { record, summary } = view;
  const [review, loaded, siblings] = await Promise.all([
    getReviewState(gateway, doctor, key),
    getPatientBundle(gateway, record.patient_id),
    listConversationSummaries(gateway, record.patient_id),
  ]);
  if (!loaded) notFound();
  const cited = new Set(citationsOf(record).map((c) => c.eventIndex));
  const encounters = loaded.bundle.encounters.filter((e) => cited.has(e.event_index));
  const parsedTurn = Number.parseInt(turn ?? "", 10);

  return (
    <ChatWorkspace
      key={key}
      sessionKey={key}
      patientId={record.patient_id}
      patient={loaded.bundle.patient}
      isFixture={summary.is_fixture}
      runModels={record.run.models ?? {}}
      segments={record.segments}
      turns={record.turns}
      turnEdits={view.turnEdits}
      briefEdits={view.briefEdits}
      criterionEdits={view.criterionEdits}
      review={review}
      viewer={{ id: doctor.id, raterId: doctor.raterId, isAdmin: doctor.isAdmin, isEngineer: doctor.isEngineer, canEdit: review.assigned || doctor.isAdmin, canRate: review.assigned, canClaim: doctor.isAdmin && !review.assigned, toolChecksOptional: doctor.role !== "engineer" }}
      encounters={encounters}
      knownSessionKeys={siblings.map((s) => s.session_key)}
      initialTurn={Number.isNaN(parsedTurn) ? 0 : parsedTurn}
    />
  );
}
