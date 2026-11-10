"""Let a note's weight category be the one the body mass index beside it names.

The corpus names a weight category next to its own index 327 times, and 306 of those agree with
the World Health Organization's adult bands -- underweight below 18.5, normal to 24.9, overweight
to 29.9, obese from 30. The 21 that disagree are all one step too heavy, and 18 of them are not
errors: the patient's problem list carries "Obesity" as a registered condition, so the assessment
is restating the problem list rather than reading the index. Seventy-two of the 80 patients listed
obese reach an index of 30 somewhere in their charts, which is what makes that reading sound -- a coded
condition outlives a few kilograms lost, and 28.8 beside a standing diagnosis is an ordinary
clinical line.

Three have no such entry, so in those the category is computed from the index and the index
disagrees:

    PT000050 visit 10   "Obesity (BMI 27.6 kg/m2)" in a patient with no chronic conditions listed
                        at all. Her chart gives 60.0 kg at 147.6 cm, so the index is right and the
                        word is the overweight band's.
    PT000260 visit 16   "The obesity (BMI 28.1)" in a patient listed with HIV, chronic kidney
                        disease, hypertension and osteoarthritis.
    PT000684 visit 1    "Overweight contributing to joint stress (BMI 24.6)" at 59 kg and 155 cm,
                        which is inside the normal range. Its plan aims at "5 % weight loss over
                        the next 3 months", a target the index does not support, so the plan moves
                        with the assessment and asks for the weight to be held instead.

Only the word moves. Every index here is the one its own chart computes, and
`let_the_note_weigh_the_body_the_chart_weighed` owns the figure where it is not.

The generator's plan is a second home for the same claim, and four summaries name obesity beside
an index that denies it. One sentence -- "Clinical knee osteoarthritis in an older adult with
obesity" -- is written on twelve bodies whose stated indices run from 21.4 to 36.2. Eight of the
twelve either carry Obesity on the problem list or reach the band, so there the word restates the
list and stands. The other four do neither: PT000134 at 25.4 and EV000226 at 27.4 are in the
overweight band, PT000684 at 24.6 is at the top of the normal one -- its note is settled above and
this is the plan's copy of the same sentence -- and EV000116 at 21.4 is squarely normal, so the
clause goes. EV000116 is thirty-eight as well, so its sentence loses the "in an older adult" that
`let_a_note_be_written_for_the_age_its_patient_is` takes off the other eleven; it is taken whole
here rather than half in each pass, so that one sentence has one owner.

Eight of the 80 listed obese never reach 30 in any visit. Four chart no height at all, and four
peak below the band -- PT000321 at 29.3, PT000472 at 29.7, PT000501 at 28.9 and PT001278 at 26.2.
That is a question about the problem list rather than about these sentences, and
`let_the_problem_list_say_what_they_have` is where it belongs.

Usage:
    python src/sampling/let_the_weight_category_be_the_one_the_index_names.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}
# Where a row's category lives when it is not a field of the note itself. The generator's plan is
# a second home for the same sentence, and a brief quotes the plan, so the word moves here too or
# the reader is shown the category the index denies.
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"

# The World Health Organization's adult bands, by the index each one starts at.
A_CATEGORY_STARTS_AT: Tuple[Tuple[float, str], ...] = (
    (30.0, "obese"), (25.0, "overweight"), (18.5, "normal"), (0.0, "underweight"))


class ACategorySettled(NamedTuple):
    """One stated weight category, as written and as its own index names it."""

    mrn: str
    at: int
    field: str
    index: float
    was: str
    instead: str


A_CATEGORY_SETTLED: Tuple[ACategorySettled, ...] = (
    ACategorySettled("PT000050", 10, "assessment", 27.6,
                     "Obesity (BMI 27.6 kg/m²) contributing to symptom burden and "
                     "functional limitation.",
                     "Overweight (BMI 27.6 kg/m²) contributing to symptom burden "
                     "and functional limitation."),
    ACategorySettled("PT000260", 16, "assessment", 28.1,
                     "The obesity (BMI 28.1) likely contributes to the joint stress.",
                     "Being overweight (BMI 28.1) likely contributes to the joint stress."),
    ACategorySettled("PT000684", 1, "assessment", 24.6,
                     "Overweight contributing to joint stress (BMI 24.6).",
                     "Weight at the upper end of the normal range (BMI 24.6), with joint loading "
                     "still worth addressing."),
    # The target the demoted category no longer supports.
    ACategorySettled("PT000684", 1, "plan", 24.6,
                     "low‑impact walking programme, aim for 5 % weight loss over the "
                     "next 3 months.",
                     "low‑impact walking programme, aiming to hold her current weight."),
    # One summary sentence names obesity beside the index that denies it, on four bodies. The
    # other eight records it is written on either carry Obesity on the problem list or reach the
    # band, so there the word restates the list and stands; these four do neither. PT000684's note
    # is settled above and this is the plan's copy of the same sentence. EV000116's sentence loses
    # both of its clauses -- a body of thirty-eight is no older adult and an index of 21.4 is no
    # obesity -- and it is taken whole here rather than half here and half in
    # `let_a_note_be_written_for_the_age_its_patient_is`, so that one sentence has one owner.
    ACategorySettled("PT000134", 2, WHERE_THE_PLAN_SUMS_IT_UP, 25.4,
                     "Clinical knee osteoarthritis in an older adult with obesity",
                     "Clinical knee osteoarthritis in an older adult who is overweight"),
    ACategorySettled("EV000226", 1, WHERE_THE_PLAN_SUMS_IT_UP, 27.4,
                     "Clinical knee osteoarthritis in an older adult with obesity",
                     "Clinical knee osteoarthritis in an older adult who is overweight"),
    ACategorySettled("PT000684", 1, WHERE_THE_PLAN_SUMS_IT_UP, 24.6,
                     "Clinical knee osteoarthritis in an older adult with obesity",
                     "Clinical knee osteoarthritis in an older adult whose weight sits at the "
                     "upper end of the normal range"),
    ACategorySettled("EV000116", 1, WHERE_THE_PLAN_SUMS_IT_UP, 21.4,
                     "Clinical knee osteoarthritis in an older adult with obesity",
                     "Clinical knee osteoarthritis"),
)


def the_category_of(index: float) -> str:
    """The World Health Organization's category for one adult body mass index.

    Args:
        index: The index in kilograms per square metre.

    Returns:
        The band's name, which is `underweight` below every other band's floor.
    """
    return next(name for floor, name in A_CATEGORY_STARTS_AT if index >= floor)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One visit's entry in the generator's planned timeline, by its own event index."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def the_passage_holding(event: Dict[str, Any], item: Optional[Dict[str, Any]],
                        field: str) -> Dict[str, Any]:
    """Where one row's category lives: the note's own fields, or the plan's summary.

    Args:
        event: The visit whose note may hold it.
        item: The plan item whose summary may hold it.
        field: The row's field.

    Returns:
        The dictionary the passage is written in.
    """
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        return item or {}
    return (event.get("note") or {}).get("note") or {}


def settled(holder: Dict[str, Any], row: ACategorySettled) -> bool:
    """Write one weight category to the band its own index names, in place.

    Args:
        holder: The note's fields or the plan item holding the category.
        row: The category as written and as the index names it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not hold the old words exactly once.
    """
    written = holder.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    holder[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's weight categories be the ones their indices name.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_file, record_file = COHORT_FILES[cohort]
    chart_path, record_path = DATA_DIR / chart_file, DATA_DIR / record_file
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    roster = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in roster}
    written = 0
    for row in A_CATEGORY_SETTLED:
        if the_cohort_of(row.mrn) != cohort:
            continue
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        written += settled(the_passage_holding(event, item, row.field), row)
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, roster)
    return {"a category its own index renames": written} if written else {}


def main() -> None:
    """Let every stated weight category be the one its index names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
