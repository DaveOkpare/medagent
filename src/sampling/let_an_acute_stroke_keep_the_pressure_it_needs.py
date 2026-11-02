"""Let an acute stroke keep the pressure its penumbra needs.

Around a fresh infarct sits tissue that is ischaemic but not yet dead, and its only perfusion comes
from a raised systemic pressure. Lowering that pressure in the first day extends the infarct, so
the pressure is left permissive and treated only above about 220/120 -- or above 185/110 when a
thrombolytic has been given. Six visits in this corpus say so, in their own words:

    PT000195    visit 27, "Blood pressure permissive unless >220/120 mmHg; maintain SBP <180 mmHg".
    PT000210    visit 10, "Maintain permissive blood pressure control; treat if systolic >220 mmHg
                or diastolic >120 mmHg".
    PT000250    visit 23, "permissively managed, aiming to keep systolic pressure below 220 mmHg".
    PT000318    visit 11, "target systolic < 180 mmHg and diastolic < 105 mmHg".
    PT001227    visit 1, "titrate to target SBP <180 mmHg and DBP <105 mmHg".
    PT001386    visit 2, "<185 mmHg and diastolic <110 mmHg, per tPA protocol".

Nine acute visits say the opposite, and one of them titrates an intravenous drug to get there:

    PT000186    visit 8, "maintain systolic <140 mmHg".
    PT000814    visit 1, "aim systolic < 140 mmHg" in a large-territory infarct with oedema.
    PT000937    visit 1, "Strict blood pressure monitoring; maintain systolic <140 mmHg".
    PT001048    visit 1, the same, beside a decompressive hemicraniectomy for malignant oedema.
    PT001102    visit 1, "IV labetalol infusion (20 mg/hour) with titration to target systolic
                < 140 mmHg" -- the one that acts on the figure rather than only recording it.
    PT001147    visits 1 and 2, "strict blood pressure control target <140/90 mmHg".
    EV000116    visit 24, "target <140/90 mmHg; initiate IV antihypertensive if >180/110 mmHg".
    EV000216    visit 25, "resume antihypertensive regimen ... aim <130/80 mmHg".

None of the nine was thrombolysed; each carries aspirin at presentation, which a thrombolytic
forbids for the first day.

Six more visits quote a figure below 140 and are left. PT000901's is an intracerebral haemorrhage,
where a systolic target near 140 is the current standard and not a fault. PT000346, PT000405 and
PT001270 attach the figure to routine monitoring, a later clinic visit or secondary prevention, and
PT000281 attaches it to starting an oral agent; in all four the figure governs the regimen rather
than the first day. PT000456's two are a chronic post-stroke record.

Usage:
    python src/sampling/let_an_acute_stroke_keep_the_pressure_it_needs.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

VISITS_LEAVING_THE_PRESSURE_PERMISSIVE = 6
VISITS_DRIVING_IT_DOWN = 9
VISITS_WHOSE_FIGURE_GOVERNS_THE_REGIMEN_AND_ARE_LEFT = 6


class AsTheTargetReads(NamedTuple):
    """One acute stroke plan driving the pressure below what the penumbra needs."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_TARGET_READS: Tuple[AsTheTargetReads, ...] = (
    AsTheTargetReads(
        "main", "PT000186", 8, "plan",
        "- Monitor blood pressure and maintain systolic <140\u202fmmHg",
        "- Monitor blood pressure and leave it permissive for the first 24 hours, treating only if systolic exceeds 220\u202fmmHg or diastolic exceeds 120\u202fmmHg"),
    AsTheTargetReads(
        "main", "PT000814", 1, "plan",
        "- Monitor blood pressure; aim systolic < 140\u202fmmHg",
        "- Monitor blood pressure and leave it permissive for the first 24 hours, treating only if systolic exceeds 220\u202fmmHg or diastolic exceeds 120\u202fmmHg"),
    AsTheTargetReads(
        "main", "PT000937", 1, "plan",
        "Strict blood pressure monitoring; maintain systolic <140 mmHg",
        "Strict blood pressure monitoring, left permissive for the first 24 hours and treated only if systolic exceeds 220\u202fmmHg or diastolic exceeds 120\u202fmmHg"),
    AsTheTargetReads(
        "main", "PT001048", 1, "plan",
        "- Strict blood pressure monitoring; maintain systolic BP < 140\u202fmmHg",
        "- Strict blood pressure monitoring, left permissive for the first 24 hours and treated only if systolic exceeds 220\u202fmmHg or diastolic exceeds 120\u202fmmHg"),
    AsTheTargetReads(
        "main", "PT001102", 1, "plan",
        "Blood pressure control: Initiate IV labetalol infusion (20 mg/hour) with titration to "
        "target systolic < 140 mmHg; transition to oral antihypertensive (e.g., amlodipine 5 mg "
        "daily) once stable.",
        "Blood pressure control: leave the pressure permissive for the first 24 hours and hold "
        "the IV labetalol infusion unless systolic exceeds 220\u202fmmHg or diastolic exceeds "
        "120\u202fmmHg; resume an oral antihypertensive (e.g., amlodipine 5 mg daily) from the "
        "second day once the deficit has stopped progressing."),
    AsTheTargetReads(
        "main", "PT001147", 1, "plan",
        "strict blood pressure control target <140/90\u202fmmHg",
        "blood pressure left permissive and treated only above 220/120\u202fmmHg"),
    AsTheTargetReads(
        "main", "PT001147", 2, "plan",
        "\u2022 Strict blood pressure monitoring; maintain systolic < 140\u202fmmHg",
        "\u2022 Strict blood pressure monitoring, left permissive for the first 24 hours and treated only if systolic exceeds 220\u202fmmHg or diastolic exceeds 120\u202fmmHg"),
    AsTheTargetReads(
        "eval", "EV000116", 24, "plan",
        "Blood pressure target <140/90\u202fmmHg; initiate IV antihypertensive if >180/110\u202fmmHg",
        "Blood pressure left permissive for the first 24 hours; initiate IV antihypertensive "
        "only if >220/120\u202fmmHg"),
    AsTheTargetReads(
        "eval", "EV000216", 25, "plan",
        "Optimize blood pressure: resume antihypertensive regimen, monitor BP q4h, aim "
        "<130/80\u202fmmHg",
        "Optimize blood pressure: hold the antihypertensive regimen for the first 24 hours, "
        "monitor BP q4h, and treat only above 220/120\u202fmmHg"),
)


def the_target_settled(encounters: Sequence[Dict[str, Any]], row: AsTheTargetReads) -> int:
    """Let one acute stroke plan leave the pressure where the penumbra needs it.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the target as it reads.

    Returns:
        1 if the target moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the target is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every acute stroke in one cohort keep the pressure it needs.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    moved = 0
    for row in AS_THE_TARGET_READS:
        if row.cohort == cohort and row.mrn in emr:
            moved += the_target_settled(emr[row.mrn], row)
    counted = {"an acute stroke driving the pressure down": moved} if moved else {}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let an acute stroke keep the pressure its penumbra needs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
