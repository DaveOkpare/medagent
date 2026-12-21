import { NextResponse } from "next/server";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";
import { setValidation } from "@/lib/validation-service";
import type { ValidationEntityType, ValidationStatus } from "@/lib/store/rows";

/** Marks an EMR record valid, flags an issue, or clears the mark: { entityType, entityKey, status: "valid" | "issue" | null, comment }. */
export async function POST(req: Request) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const body = await readJsonObject(req);
    const { entityType, entityKey, status, comment } = body;
    if (typeof entityType !== "string" || typeof entityKey !== "string") {
      throw new ReviewError(400, "entityType and entityKey are required.");
    }
    if (status !== null && status !== "valid" && status !== "issue") throw new ReviewError(400, "status must be valid, issue or null.");
    await setValidation(await getStore(), doctor, {
      entityType: entityType as ValidationEntityType,
      entityKey,
      status: status as ValidationStatus | null,
      comment: typeof comment === "string" ? comment : "",
    });
    return NextResponse.json({ ok: true });
  });
}
