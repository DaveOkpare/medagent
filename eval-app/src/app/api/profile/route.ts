import { NextResponse } from "next/server";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";
import { getAuthProvider } from "@/lib/store";

/** The signed-in user's own preferences: { engineerView: boolean } (admins only; engineers always see it). */
export async function PATCH(req: Request) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const body = await readJsonObject(req);
    if (typeof body.engineerView !== "boolean") throw new ReviewError(400, "engineerView must be true or false.");
    if (doctor.role === "clinician") throw new ReviewError(403, "Only admins and engineers can change this view.");
    await getStore();
    const updated = await getAuthProvider().updateProfile(doctor.id, { engineerView: body.engineerView });
    return NextResponse.json({ doctor: updated });
  });
}
