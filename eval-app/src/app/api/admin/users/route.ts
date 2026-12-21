import { NextResponse } from "next/server";
import { readJsonObject, requireAdmin, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";
import { getAuthProvider } from "@/lib/store";
import { ROLES, type Role } from "@/lib/types";

/** Changes an account's role: { userId, role }. The last admin cannot be demoted. */
export async function PATCH(req: Request) {
  return respond(async () => {
    const admin = await requireAdmin();
    const body = await readJsonObject(req);
    if (typeof body.userId !== "string" || !ROLES.includes(body.role as Role)) {
      throw new ReviewError(400, "userId and a valid role are required.");
    }
    await getStore();
    const auth = getAuthProvider();
    const admins = (await auth.list()).filter((d) => d.isAdmin);
    if (body.userId === admin.id && body.role !== "admin" && admins.length === 1) {
      throw new ReviewError(409, "You are the only admin; promote someone else first.");
    }
    const updated = await auth.updateProfile(body.userId, { role: body.role as Role });
    if (!updated) throw new ReviewError(404, "Account not found.");
    return NextResponse.json({ doctor: updated });
  });
}
