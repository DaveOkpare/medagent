import { NextResponse } from "next/server";
import { exportRatingRows, exportScoreRows } from "@/lib/compare-service";
import { CONTRIBUTION_COLUMNS, exportContributionRows } from "@/lib/contributions-export";
import { toCsv } from "@/lib/csv";
import { RATING_COLUMNS, SCORE_COLUMNS } from "@/lib/export-rows";
import { requireAdmin, respond } from "@/lib/guard";
import { ReviewError } from "@/lib/review-error";
import { getStore } from "@/lib/server";

const EXPORT_FORMATS = ["csv", "json", "scores", "contributions"] as const;
type ExportFormat = (typeof EXPORT_FORMATS)[number];

function attachment(body: string, filename: string, contentType: string): NextResponse {
  return new NextResponse(body, {
    headers: {
      "Content-Type": contentType,
      "Content-Disposition": `attachment; filename="${filename}"`,
      "Cache-Control": "no-store",
    },
  });
}

/**
 * Admin-only export of submitted reviews, raters identified by anonymised id.
 *   ?format=csv     one row per session x message x rater x criterion (default)
 *   ?format=json    the same rows as JSON

 *   ?format=contributions  every message, criterion and correction a doctor wrote,
 *                   tagged clinician_added or clinician_edit; CSV, or JSON with &as=json
 *   ?format=scores  one row per session x rater x side (earned, available,
 *                   score); CSV, or JSON with &as=json
 */
export async function GET(req: Request) {
  return respond(async () => {
    await requireAdmin();
    const params = new URL(req.url).searchParams;
    const format = (params.get("format") ?? "csv") as ExportFormat;
    if (!EXPORT_FORMATS.includes(format)) throw new ReviewError(400, "format must be csv, json, scores or contributions.");
    const gateway = await getStore();
    if (format === "contributions") {
      const rows = await exportContributionRows(gateway);
      if (params.get("as") === "json") return attachment(JSON.stringify(rows, null, 2), "contributions.json", "application/json");
      return attachment(toCsv(CONTRIBUTION_COLUMNS, rows), "contributions.csv", "text/csv; charset=utf-8");
    }
    if (format === "scores") {
      const rows = await exportScoreRows(gateway);
      if (params.get("as") === "json") return attachment(JSON.stringify(rows, null, 2), "scores.json", "application/json");
      return attachment(toCsv(SCORE_COLUMNS, rows), "scores.csv", "text/csv; charset=utf-8");
    }
    const rows = await exportRatingRows(gateway);
    if (format === "json") return attachment(JSON.stringify(rows, null, 2), "ratings.json", "application/json");
    return attachment(toCsv(RATING_COLUMNS, rows), "ratings.csv", "text/csv; charset=utf-8");
  });
}
