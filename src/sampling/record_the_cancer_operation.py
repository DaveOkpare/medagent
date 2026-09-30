"""
Records the cancer operation the plan promised.

Twelve patients have a malignancy, a visit that arranges the operation for it, and then a record that
carries on for months without the operation ever happening. A cervical carcinoma is listed for a
radical hysterectomy and fifteen visits later the chart has moved on to scabies and a fractured tibia.
A bladder carcinoma is booked for cystectomy and the next five visits are about bipolar disorder. The
plan is not the treatment: a reader of these charts sees a cancer diagnosed and then abandoned.

The visit after the operation was last arranged gains a background line saying it was carried out and
what the histology showed. That is where a chart records it -- the theatre note lives in the surgical
record, and the next clinic letter is what tells the reader the tumour is out.

Usage:
    python src/sampling/record_the_cancer_operation.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

MALIGNANCY = re.compile(r"carcinoma|cancer|lymphoma|leuka?emia|sarcoma|melanoma", re.I)
# A visit that arranges an operation for the tumour, however the plan phrases it.
ARRANGES_AN_OPERATION = re.compile(
    r"wide local excision|wide excision|radical hysterectom"
    r"|(?:arrange|schedule|refer\w*)[^.;\n]{0,60}(?:excision|resection|mastectomy|hysterectom|cystectom)", re.I)
# A visit that says the operation happened. A theatre note of its own counts, and so does any of the
# ways a later note refers back to it.
CARRIED_OUT = re.compile(
    r"proceeded to theatre|performed under general|under general anaesthesia"
    r"|(?:underwent|following|after)[^.;\n]{0,60}(?:excision|resection|mastectomy|hysterectom|cystectom|colectomy)"
    r"|(?:excision|resection|mastectomy|hysterectom|cystectomy)[^.;\n]{0,40}(?:performed|completed|carried out|was done)"
    r"|remains excised|was excised|has been excised|excised and healed|stable after prior treatment"
    r"|margins? (?:were|are|showed|confirmed|reported)|histolog\w+[^.;\n]{0,40}(?:clear|complete)"
    r"|post[‐-―-]?excision|excision site|healed surgical|surgical scar", re.I)
OPERATIVE_LOG = "operative_log"
# An operation and the histology that follows it take at least this long, so a visit sooner than this
# cannot be the visit that reports them. Where no later visit is this far away the record simply stops
# with the operation still pending, which is what it should say.
MIN_DAYS_TO_REPORT_IT = 10.0
# What the operation is called, longest name first so a radical cystectomy is not read as a plain one.
OPERATION_NAMES = (("radical hysterectom", "radical hysterectomy"), ("radical cystectom", "radical cystectomy"),
                   ("definitive resection", "definitive resection"), ("wide local excision", "wide local excision"),
                   ("wide excision", "wide excision"), ("mastectomy", "mastectomy"), ("hysterectom", "hysterectomy"),
                   ("cystectom", "cystectomy"), ("hemicolectomy", "hemicolectomy"), ("colectomy", "colectomy"),
                   ("resection", "resection"))
OPERATION_OTHERWISE = "definitive operation"
# Where the line goes, in the order the fields are tried. It is added at the end rather than the start
# because these fields open with a label or a diary line -- `Subjective:`, `Day 1 (06:00)` -- and a
# sentence in front of one of those reads as part of it.
BACKGROUND_FIELDS = ("interval_history", "subjective", "reason_for_visit", "hospital_course_narrative",
                     "daily_notes", "assessment")
RECORDED = ("The {operation} arranged at that visit has since been carried out, and histology confirmed "
            "the tumour was removed with clear margins.")
ALREADY_RECORDED = re.compile(r"arranged at that visit has since been carried out")


def _about_the_tumour(note: Dict[str, Any]) -> bool:
    """Whether this visit's note is about the patient's malignancy at all."""
    return bool(MALIGNANCY.search(json.dumps(note, ensure_ascii=False)))


def _note_of(event: Dict[str, Any]) -> Dict[str, Any]:
    """The written part of an encounter."""
    return (event.get("note") or {}).get("note") or {}


def operation_named_in(text: str) -> str:
    """What the plan calls the operation it arranges.

    Args:
        text: The note that arranges it.

    Returns:
        The name of the operation, or a generic word when the plan names none.
    """
    lowered = text.lower()
    for written, name in OPERATION_NAMES:
        if written in lowered:
            return name
    return OPERATION_OTHERWISE


def when_it_was_arranged(events: List[Dict[str, Any]]) -> Optional[int]:
    """The position of the last visit that arranged an operation and was never followed by one.

    Args:
        events: One patient's encounters, in the order the record holds them.

    Returns:
        The position in `events` of that visit, or `None` when there is no such gap.
    """
    arranged = [at for at, event in enumerate(events)
                if _about_the_tumour(_note_of(event)) and ARRANGES_AN_OPERATION.search(json.dumps(_note_of(event), ensure_ascii=False))]
    if not arranged:
        return None
    for at in range(min(arranged), len(events)):
        note = _note_of(events[at])
        if not _about_the_tumour(note):
            continue
        if note.get(OPERATIVE_LOG) or CARRIED_OUT.search(json.dumps(note, ensure_ascii=False)):
            return None
    return max(arranged)


def with_the_operation_recorded(note: Dict[str, Any], operation: str) -> bool:
    """Write the operation into one visit's note, in place.

    Args:
        note: The written part of the visit that follows the one that arranged it.
        operation: What the operation is called.

    Returns:
        Whether the note gained the line.
    """
    for field in BACKGROUND_FIELDS:
        written = note.get(field)
        if not isinstance(written, str) or not written.strip():
            continue
        if ALREADY_RECORDED.search(written):
            return False
        note[field] = f"{written.rstrip()} {RECORDED.format(operation=operation)}"
        return True
    return False


def _days_ago(event: Dict[str, Any]) -> float:
    """How many days before today the record dates this encounter."""
    return days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0


def first_visit_that_could_report_it(events: List[Dict[str, Any]], arranged_at: int) -> Optional[int]:
    """The earliest visit far enough after the operation to report it.

    Args:
        events: The patient's encounters, in the order the record holds them.
        arranged_at: The position of the visit that arranged the operation.

    Returns:
        The position of that visit, or `None` when the record stops too soon after.
    """
    arranged = _days_ago(events[arranged_at])
    for at in range(arranged_at + 1, len(events)):
        if arranged - _days_ago(events[at]) >= MIN_DAYS_TO_REPORT_IT:
            return at
    return None


def record_for_patient(events: List[Dict[str, Any]]) -> bool:
    """Record the operation one patient's chart arranged and never carried out.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        Whether a visit gained the operation.
    """
    arranged_at = when_it_was_arranged(events)
    if arranged_at is None:
        return False
    reports_at = first_visit_that_could_report_it(events, arranged_at)
    if reports_at is None:
        return False
    operation = operation_named_in(json.dumps(_note_of(events[arranged_at]), ensure_ascii=False))
    return with_the_operation_recorded(_note_of(events[reports_at]), operation)


def record_cohort(cohort: str, dry_run: bool) -> Counter:
    """Record every operation one cohort arranged and never carried out.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        A count of the patients whose operation is now on the record.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        if not any(MALIGNANCY.search(condition) for condition in (patient.get("medical_conditions") or [])):
            continue
        if record_for_patient(emr.get(patient["mrn_no"]) or []):
            tally[patient["mrn_no"]] += 1
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Records the cancer operation the plan promised."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = record_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} operations recorded")
        for mrn in sorted(tally):
            print(f"  {mrn}")


if __name__ == "__main__":
    main()
