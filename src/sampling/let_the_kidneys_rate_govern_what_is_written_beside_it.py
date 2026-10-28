"""Let the kidney's own rate govern the stage and the schedule written beside it.

A chronic kidney disease stage is a band of the filtration rate, so a record that states both is
checkable against itself, and a drug the kidney clears is checkable against the same figure.

**The stage.** A kidney loses function and does not get it back, so a record's stage labels can hold
or worsen and nothing else. Three break that.

EV000171's rate falls 96, then 45, then 17, then 8 over six years, and two of her labels are out of
step with it. Visit 8 reads "Chronic kidney disease (stage 5) -- stable" two years ago, when every
rate the record holds is 17 and her own visit 12 a year later reads stage 4; the band is 4. Visit 2,
six years ago, lists "CKD stage 3a" among her comorbidities at a rate of 96, which is a normal
kidney -- her stage 3a is first recorded two years after that, at a rate of 45, so the mention is
premature and comes out of the list.

PT000051's visit 2, seven years ago, reads "CKD stage 4" and her next three visits read stage 3a
and 3b at rates of 47 and 30. Four to 3a is the wrong direction, so the earliest label becomes
stage 3.

Two were read as stage errors and are not. PT000209's visit 1, "stage 2 essential hypertension,
with a blood pressure of 180/110", stages the blood pressure, and 180/110 is stage 2 hypertension
exactly. PT000167's visit 22 reads stage 4 beside a rate of 9, and its own diagnoses are "Acute
Kidney Injury, unspecified" with "Chronic Kidney Disease, stage 4": a rate of 9 is the nadir of the
injury and 20 is the chronic baseline her next visit returns to. An acute injury is allowed to drop
the rate below the chronic band, which is also what PT000173's visit 12 does, and that record has a
pass of its own.

**The schedule.** Thirty-two morphine orders sit at a filtration rate under fifteen, where morphine
accumulates as its active metabolite. Twenty-nine are already written at two to two and a half
milligrams, which is the renally reduced schedule, and they stay: the alternative the guidelines
prefer is fentanyl, which this corpus stocks twice, and the reduction these orders carry is what a
district hospital does instead.

The three that are not reduced are EV000127's, at five milligrams orally every six hours with a
rate of thirteen, thirteen and nine. Her own notes say what was meant three times over -- "Morphine
5 mg PO was given PRN for pain", "Analgesia was continued PRN with further morphine doses as
required", "Continue oral morphine PRN for breakthrough pain" -- against one mention of "scheduled
morphine". So the order takes the as-needed schedule its own note describes, which is also the one
her rate allows, and the stray "scheduled" follows.

EV000171's enoxaparin was read as a dosing error and is not one. Eighty milligrams once daily in an
83.5 kg woman is one milligram per kilogram once daily, which is the treatment dose at a filtration
rate below thirty.

Usage:
    python src/sampling/let_the_kidneys_rate_govern_what_is_written_beside_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# Where each chronic kidney disease stage begins, as a filtration rate.
WHERE_EACH_STAGE_BEGINS = ((90, 1), (60, 2), (30, 3), (15, 4), (0, 5))
# The reduced schedule a failing kidney allows an opioid to be given on.
WHEN_A_FAILING_KIDNEY_ALLOWS_AN_OPIOID = "as needed"


class AsTheStageIsRead(NamedTuple):
    """One passage naming a stage the rate beside it does not put the kidney in."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_STAGE_IS_READ: Dict[str, Tuple[AsTheStageIsRead, ...]] = {
    "train": (
        AsTheStageIsRead("PT000051", 2, "assessment",
                         "chronic kidney disease (CKD stage\u202f4)",
                         "chronic kidney disease (CKD stage\u202f3)"),
    ),
    "eval": (
        AsTheStageIsRead("EV000171", 8, "assessment",
                         "Chronic kidney disease (stage\u202f5)",
                         "Chronic kidney disease (stage\u202f4)"),
        AsTheStageIsRead("EV000171", 2, "assessment",
                         "Co\u2011morbidities (CKD stage\u202f3a, type\u202f2 diabetes, "
                         "Alzheimer\u2019s disease)",
                         "Co\u2011morbidities (type\u202f2 diabetes, Alzheimer\u2019s disease)"),
    ),
}


class AsTheScheduleIsRead(NamedTuple):
    """One order of a drug the kidney clears, written on a schedule the rate does not allow."""

    mrn: str
    at: int
    drug: str
    was: str
    instead: str


AS_THE_SCHEDULE_IS_READ: Dict[str, Tuple[AsTheScheduleIsRead, ...]] = {
    "train": (),
    "eval": (
        AsTheScheduleIsRead("EV000127", 3, "morphine", "every 6 hours",
                            WHEN_A_FAILING_KIDNEY_ALLOWS_AN_OPIOID),
        AsTheScheduleIsRead("EV000127", 6, "morphine", "every 6 hours",
                            WHEN_A_FAILING_KIDNEY_ALLOWS_AN_OPIOID),
        AsTheScheduleIsRead("EV000127", 15, "morphine", "every 6 hours",
                            WHEN_A_FAILING_KIDNEY_ALLOWS_AN_OPIOID),
    ),
}


AS_THE_PASSAGE_FOLLOWS: Dict[str, Tuple[AsTheStageIsRead, ...]] = {
    "train": (),
    "eval": (
        AsTheStageIsRead("EV000127", 3, "daily_notes",
                         "Pain improved after scheduled morphine",
                         "Pain improved after the morphine"),
    ),
}


def the_stage_of(rate: float) -> int:
    """The chronic kidney disease stage a filtration rate falls in.

    Args:
        rate: A filtration rate in mL/min/1.73m2.

    Returns:
        The stage, 1 through 5.
    """
    return next(stage for floor, stage in WHERE_EACH_STAGE_BEGINS if rate >= floor)


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def read_as_the_stage(event: Dict[str, Any], row: AsTheStageIsRead) -> bool:
    """Write one passage's stage to the band its own rate puts the kidney in, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the stage.

    Returns:
        Whether the field was written, which is `False` once it already reads the new stage.

    Raises:
        ValueError: If the field does not name the old stage exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def read_as_the_schedule(event: Dict[str, Any], row: AsTheScheduleIsRead) -> bool:
    """Write one order's frequency to the schedule the kidney allows, in place.

    Args:
        event: The visit whose orders are rewritten in place.
        row: The drug and the two readings of its frequency.

    Returns:
        Whether the order was written, which is `False` once it already reads the new schedule.

    Raises:
        ValueError: If the visit does not order that drug on the old schedule exactly once.
    """
    holding = [order for order in event.get("medications") or []
               if order.get("drug_name") == row.drug]
    if not holding:
        msg = f"{row.mrn} visit {row.at} does not order {row.drug!r}"
        raise ValueError(msg)
    already = [order for order in holding if order.get("frequency") == row.instead]
    if len(already) == len(holding):
        return False
    adrift = [order for order in holding if order.get("frequency") == row.was]
    if len(adrift) != 1:
        msg = (f"{row.mrn} visit {row.at} orders {row.drug!r} {row.was!r} "
               f"{len(adrift)} times, not once")
        raise ValueError(msg)
    adrift[0]["frequency"] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's kidney rates govern the stages and schedules beside them.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for because, table, settle in (
            ("a stage the rate beside it denies", AS_THE_STAGE_IS_READ, read_as_the_stage),
            ("a passage naming a schedule the order no longer carries", AS_THE_PASSAGE_FOLLOWS,
             read_as_the_stage),
            ("an opioid on a schedule a failing kidney does not allow", AS_THE_SCHEDULE_IS_READ,
             read_as_the_schedule)):
        written = 0
        for row in table[cohort]:
            event = the_visit_at(chart.get(row.mrn) or [], row.at)
            if event is None:
                msg = f"No visit {row.at} of {row.mrn}"
                raise ValueError(msg)
            written += settle(event, row)
        if written:
            counted[because] = written
    if counted and not dry_run:
        write(path, chart)
    return counted


def main() -> None:
    """Let every kidney's rate govern the stage and the schedule written beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
