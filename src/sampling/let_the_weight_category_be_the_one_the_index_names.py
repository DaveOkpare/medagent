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
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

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


def settled(event: Dict[str, Any], row: ACategorySettled) -> bool:
    """Write one weight category to the band its own index names, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The category as written and as the index names it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's weight categories be the ones their indices name.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    written = 0
    for row in A_CATEGORY_SETTLED:
        if the_cohort_of(row.mrn) != cohort:
            continue
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += settled(event, row)
    if written and not dry_run:
        write(chart_path, chart)
    return {"a category its own index renames": written} if written else {}


def main() -> None:
    """Let every stated weight category be the one its index names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
