import { redirect } from "next/navigation";
import { AdminClient } from "@/components/admin/admin-client";
import { AdminOnly } from "@/components/admin/admin-only";
import { listAdminSessions, listRaterAccounts } from "@/lib/assignment-repo";
import { getCurrentDoctor } from "@/lib/auth";

export const dynamic = "force-dynamic";
export const metadata = { title: "Admin · MedAgent Review" };

export default async function AdminPage() {
  const doctor = await getCurrentDoctor();
  if (!doctor) redirect("/login?next=/admin");
  if (!doctor.isAdmin) return <AdminOnly />;

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-8 sm:px-6">
      <h1 className="text-2xl font-semibold tracking-tight text-ink">Admin</h1>
      <p className="mb-6 mt-1 text-sm text-ink-muted">
        Assign sessions to raters, follow progress, compare double-rated sessions and export the ratings.
      </p>
      <AdminClient sessions={await listAdminSessions()} raters={await listRaterAccounts()} />
    </div>
  );
}
