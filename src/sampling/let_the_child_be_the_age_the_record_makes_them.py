"""Give a child's note the age the record's own dates give them.

Fourteen notes look back past the patient's birth: a four-day-old infant whose mother "recalls that
five months ago Nametebi was seen for an irritant diaper rash", a one-year-old who "has not been
examined since two years ago". In every case but two the episode being recalled is a real visit a
few days or months earlier, and only the interval is wrong, so the interval is rewritten to the gap
the record actually holds.

The milestones those same records claim too early -- walking unaided at eight months, walking
independently at three weeks -- are read by hand in `let_each_named_record_say_one_thing`. Each of
the eight sits in a different sentence, and a phrase that fits one of them turns another into
"has been holding her head steady a fever".

Usage:
    python src/sampling/let_the_child_be_the_age_the_record_makes_them.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = 30.4
DAYS_PER_WEEK = 7.0
# Only a child's record is read: an adult's own history reaches back further than the corpus does.
A_CHILD_IS_UNDER = 6.0
# How much slack the arithmetic gets, so a note saying "a year ago" on a child's first birthday is
# not read as impossible.
AS_CLOSE_AS_A_NOTE_GETS_IT = 0.05

# How a note writes an interval, and the words it writes small numbers with.
AN_INTERVAL = re.compile(
    r"\b(?:(\d+)|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"[\s  ‑-]*(year|month|week|day)s?\s+(?:ago|earlier|previously|before)\b",
    re.IGNORECASE)
AS_A_NUMBER = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
               "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
DAYS_IN = {"year": DAYS_PER_YEAR, "month": DAYS_PER_MONTH, "week": DAYS_PER_WEEK, "day": 1.0}
# The unit an interval is written in, by how long it is, and how a gap of no days at all is put: the
# episode was seen at the same attendance, not a number of days before it.
A_GAP_IS_THE_SAME_DAY_UNDER = 1.0
AT_THE_SAME_ATTENDANCE = "at the same visit"
A_GAP_IS_WRITTEN_IN_DAYS_UNDER = 14.0
A_GAP_IS_WRITTEN_IN_WEEKS_UNDER = 70.0

def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str(encounter["metadata"].get("date_offset") or "")) or 0.0)


def the_age_at(patient: Dict[str, Any], encounter: Dict[str, Any]) -> float:
    """How old the patient was at one visit, in years.

    Args:
        patient: The patient, whose age is their age today.
        encounter: The visit.

    Returns:
        Their age in years at that visit.
    """
    return float(patient.get("age") or 0) - _when(encounter) / DAYS_PER_YEAR


def the_gap_written(days: float, was: str) -> str:
    """One interval, in the unit a note would use for it.

    Args:
        days: How many days the gap is.
        was: The interval as the note wrote it, for the word it ends with.

    Returns:
        The interval, as "earlier today", "five days ago" or "two months earlier".
    """
    ends_with = was.rsplit(maxsplit=1)[-1]
    if days < A_GAP_IS_THE_SAME_DAY_UNDER:
        return AT_THE_SAME_ATTENDANCE
    if days < A_GAP_IS_WRITTEN_IN_DAYS_UNDER:
        counted, unit = max(round(days), 1), "day"
    elif days < A_GAP_IS_WRITTEN_IN_WEEKS_UNDER:
        counted, unit = max(round(days / DAYS_PER_WEEK), 1), "week"
    else:
        counted, unit = max(round(days / DAYS_PER_MONTH), 1), "month"
    return f"{counted:.0f} {unit}{'s' if counted != 1 else ''} {ends_with}"


def the_visit_before(encounters: Sequence[Dict[str, Any]],
                     encounter: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The most recent visit before one, which is what a look-back is recalling.

    A visit on an earlier day is preferred, because "since her previous appointment" means the last
    time the patient came in. A visit on the same day is taken only where the record holds no
    earlier one: the corpus records two problems seen at one attendance as two visits, and the
    second recalling the first is recalling something seen that morning.

    Args:
        encounters: The patient's visits.
        encounter: The visit doing the recalling.

    Returns:
        The earlier visit, or `None` where this is the first.
    """
    on_an_earlier_day = [one for one in encounters if _when(one) > _when(encounter)]
    if on_an_earlier_day:
        return min(on_an_earlier_day, key=_when)
    same_day = [one for one in encounters
                if one is not encounter and _when(one) == _when(encounter)]
    return same_day[0] if same_day else None


def _the_interval_in_years(match: "re.Match[str]") -> float:
    """How long an interval is, in years."""
    counted = int(match.group(1)) if match.group(1) else AS_A_NUMBER.get(
        match.group(0).split()[0].lower(), 0)
    return counted * DAYS_IN[match.group(2).lower()] / DAYS_PER_YEAR


def the_lookbacks_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                          encounter: Dict[str, Any]) -> Tuple[int, List[str]]:
    """Rewrite every look-back in one visit that reaches past the patient's birth, in place.

    Args:
        patient: The patient.
        encounters: All their visits, for the one being recalled.
        encounter: The visit whose note is corrected in place.

    Returns:
        How many fields changed, and the look-backs with no earlier visit to name.
    """
    age = the_age_at(patient, encounter)
    earlier = the_visit_before(encounters, encounter)
    body = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    orphaned: List[str] = []
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = written
        for match in reversed(list(AN_INTERVAL.finditer(written))):
            if _the_interval_in_years(match) <= age + AS_CLOSE_AS_A_NOTE_GETS_IT:
                continue
            if earlier is None:
                orphaned.append(f"E{encounter['metadata']['event_index']} [{field}]: "
                                f"{match.group(0)}")
                continue
            settled = (settled[:match.start()]
                       + the_gap_written(_when(earlier) - _when(encounter), match.group(0))
                       + settled[match.end():])
        if settled != written:
            body[field] = settled
            changed += 1
    return changed, orphaned


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settle one cohort's children's notes."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    intervals = 0
    orphaned: Dict[str, List[str]] = {}
    for patient in patients:
        if float(patient.get("age") or 0) >= A_CHILD_IS_UNDER:
            continue
        encounters = emr.get(patient["mrn_no"]) or []
        for encounter in encounters:
            took, loose = the_lookbacks_settled(patient, encounters, encounter)
            intervals += took
            if loose:
                orphaned.setdefault(patient["mrn_no"], []).extend(loose)
    if intervals and not dry_run:
        write(DATA_DIR / emr_file, emr)
    counted: Dict[str, Any] = {}
    if intervals:
        counted["a look-back brought to the visit it recalls"] = intervals
    if orphaned:
        counted["a look-back with no earlier visit to name"] = orphaned
    return counted


def main() -> None:
    """Let the child be the age the record makes them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
