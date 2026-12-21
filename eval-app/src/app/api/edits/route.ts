import { NextResponse } from "next/server";
import { editHistory, recordEdit } from "@/lib/edit-service";
import { readJsonObject, requireDoctor, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";
import type { EditEntityType } from "@/lib/store/rows";

const ENTITY_TYPES: EditEntityType[] = ["encounter", "turn", "criterion", "brief"];

function entityType(value: unknown): EditEntityType {
  if (!ENTITY_TYPES.includes(value as EditEntityType)) throw new ReviewError(400, "Unknown entityType.");
  return value as EditEntityType;
}

/** Stores an edit beside the original: { entityType, entityKey, field, value, reason }. */
export async function POST(req: Request) {
  return respond(async () => {
    const doctor = await requireDoctor();
    const body = await readJsonObject(req);
    if (typeof body.entityKey !== "string" || typeof body.field !== "string") {
      throw new ReviewError(400, "entityKey and field are required.");
    }
    const edit = await recordEdit(await getStore(), doctor, {
      entityType: entityType(body.entityType),
      entityKey: body.entityKey,
      field: body.field,
      value: body.value,
      reason: typeof body.reason === "string" ? body.reason : "",
    });
    return NextResponse.json({ edit });
  });
}

/** History of one record: ?entityType=...&entityKey=... */
export async function GET(req: Request) {
  return respond(async () => {
    await requireDoctor();
    const params = new URL(req.url).searchParams;
    const key = params.get("entityKey");
    if (!key) throw new ReviewError(400, "entityKey is required.");
    return NextResponse.json({ history: await editHistory(await getStore(), entityType(params.get("entityType")), key) });
  });
}
