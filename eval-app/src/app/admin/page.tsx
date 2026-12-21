import { redirect } from "next/navigation";
import { AdminClient } from "@/components/admin/admin-client";
import { PageHeader, Stat } from "@/components/ui";
import { listAdminSessions, listRaterAccounts } from "@/lib/assignment-service";
import { getCurrentDoctor } from "@/lib/auth";
import { getStore } from "@/lib/server";

export default async function AdminPage() {
  const doctor = await getCurrentDoctor();
  if (!doctor?.isAdmin) redirect("/");
  const gateway = await getStore();
  const [sessions, raters] = await Promise.all([listAdminSessions(gateway), listRaterAccounts(gateway)]);
  const doubleRated = sessions.filter((s) => s.isDoubleRated).length;
  const submitted = sessions.reduce((n, s) => n + s.assignees.filter((a) => a.status === "submitted").length, 0);
  return (
    <div className="mx-auto max-w-[1100px] px-4 py-6 sm:px-6">
      <PageHeader title="Admin" subtitle="Assign every conversation to two independent doctors, follow progress, then export the ratings." />
      <div className="mb-6 grid gap-3 sm:grid-cols-4">
        <Stat label="Conversations" value={sessions.length} />
        <Stat label="Two raters" value={doubleRated} hint={`of ${sessions.length}`} />
        <Stat label="Submitted reviews" value={submitted} />
        <Stat label="Accounts" value={raters.length} />
      </div>
      <AdminClient sessions={sessions} raters={raters} />
    </div>
  );
}
