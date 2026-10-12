"""
Gives the second of two same-day visits a day of its own.

Thirty-eight times a patient has two visits carrying the same diagnoses, the same date and the same
care setting. A review read them as duplicate records, and some are; but reading the notes shows
three different things wearing one shape.

Two of them are one admission. A discharge summary and a ward round note from the same inpatient
stay share a date because they belong to the same stay, which is how an inpatient record is kept.
Those are correct and stay as they are: two notes written on one admission are not two admissions.

Some are the same consultation written twice. PT000036's two cataract visits take the same history
over the same two years, measure the same 6/36 and 6/18, and refer for the same operation.

And most are a visit and its follow-up, where the follow-up has been stamped with the first visit's
date. PT000025's second note says in its own first sentence that the emergency visit it follows was
three months ago, and then carries that visit's date.

All three of the last two kinds are settled the same way, by letting the later visit have its own
day. Separating them loses nothing: a cataract reviewed again a few weeks later while the patient
waits for surgery is an ordinary record, and the severity of PT000036's second visit has already
risen from mild to moderate, which is what a second look at a ripening cataract finds. Dropping one
of the pair would throw away a note and whatever cites it, so nothing is dropped.

The later visit moves forward in time, by the interval a review of that illness would take, as far
as the room before the next visit allows. A follow-up written in an emergency department is also
moved to the clinic, because a patient who comes back for review does not come back through the
emergency door.

Usage:
    python src/sampling/let_two_visits_have_two_days.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.the_plan_beside_each_visit import kept_in_step, the_planned_event
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# A bed, where two notes on one date are two notes on one admission.
ONE_ADMISSION = re.compile(r"inpatient|intensive care|\bICU\b|\bward\b|high[- ]dependency", re.I)
# Where a patient comes back for review, and where they do not.
THE_EMERGENCY_DOOR = re.compile(r"emergency", re.I)
A_REVIEW_HAPPENS_AT = "Outpatient Clinic"
# The corpus writes a non-breaking hyphen inside a word, so a pattern that wants one accepts any.
A_HYPHEN = r"[\u2010-\u2015-]"
# What a note says when it is a later look at an illness already seen.
A_LATER_LOOK = re.compile(rf"follow{A_HYPHEN}?\s?up|since (?:the )?(?:last|previous|admission|discharge)|"
                          rf"reviewed today|re{A_HYPHEN}?attend|returns? (?:today|for)|"
                          rf"review (?:visit|appointment)|convalescen|post{A_HYPHEN}?\s?discharge|"
                          rf"re{A_HYPHEN}?presents? for|comes? back", re.I)
# How long a review of an illness takes to come round, and the least room worth splitting into.
A_REVIEW_FOLLOWS_AFTER_DAYS = 28.0
A_DAY_OF_ITS_OWN_NEEDS_DAYS = 2.0
# How recent a visit this pass will make the last one in a record.
THE_MOST_RECENT_A_VISIT_GETS_DAYS = 3.0


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _setting(encounter: Dict[str, Any]) -> str:
    """Where a visit happened."""
    return str((encounter.get("metadata") or {}).get("setting") or "")


def _written(encounter: Dict[str, Any]) -> str:
    """Everything a visit's note says."""
    return " ".join(str(value) for value in ((encounter.get("note") or {}).get("note") or {}).values()
                    if isinstance(value, str))


def is_one_admission(encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether same-day visits are notes from one inpatient stay rather than separate visits.

    Args:
        encounters: The visits sharing a date, diagnoses and setting.

    Returns:
        `True` if they belong to one admission.
    """
    return bool(encounters) and bool(ONE_ADMISSION.search(_setting(encounters[0])))


def same_day_groups(encounters: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Every set of a patient's visits sharing diagnoses, date and setting.

    Args:
        encounters: The patient's visits.

    Returns:
        One list per set of two or more, each in visit order, admissions left out.
    """
    together: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        named = tuple(sorted(str(item.get("name") or "")
                             for item in metadata.get("diagnoses") or []))
        if not any(named):
            continue
        together[(named, str(metadata.get("date_offset") or ""),
                  str(metadata.get("setting") or ""))].append(encounter)
    in_order = (sorted(group, key=lambda item: int((item.get("metadata") or {}).get("event_index") or 0))
                for group in together.values() if len(group) > 1)
    return [group for group in in_order if not is_one_admission(group)]


def _event_index(encounter: Dict[str, Any]) -> int:
    """Which visit in a record this is."""
    return int((encounter.get("metadata") or {}).get("event_index") or 0)


def the_room_after(event_index: int, encounters: Sequence[Dict[str, Any]]) -> float:
    """How many days there are before the next visit in the record's own order.

    The visits are ordered by `event_index` and their dates have to run the same way, so the room
    is bounded by the next visit by index rather than by whichever visit happens to be next in
    time. PT000454's third visit shares its first visit's date, which leaves the second visit no
    room at all however much later the record goes on.

    Args:
        event_index: The visit the room runs from.
        encounters: The patient's visits.

    Returns:
        The days to the next visit by index, or to today's floor if it is the last.
    """
    here = next((_days_ago(item) for item in encounters if _event_index(item) == event_index), None)
    if here is None:
        return 0.0
    after = [(_event_index(item), _days_ago(item)) for item in encounters
             if _event_index(item) > event_index and _days_ago(item) is not None]
    return here - (min(after)[1] if after else THE_MOST_RECENT_A_VISIT_GETS_DAYS)


def the_days_of(group: Sequence[Dict[str, Any]],
                encounters: Sequence[Dict[str, Any]]) -> List[Optional[float]]:
    """A day for each visit in a same-day group, the first keeping the day they shared.

    Args:
        group: The visits sharing a date, in visit order.
        encounters: The patient's visits, for the room after the shared date.

    Returns:
        One date per visit in days before today, `None` where there is no room to move it.
    """
    shared = _days_ago(group[0])
    if shared is None:
        return [None] * len(group)
    room = the_room_after(_event_index(group[-1]), encounters)
    to_move = len(group) - 1
    step = min(A_REVIEW_FOLLOWS_AFTER_DAYS, room / (to_move + 1))
    if step < A_DAY_OF_ITS_OWN_NEEDS_DAYS:
        return [None] * len(group)
    return [shared] + [shared - step * (position + 1) for position in range(to_move)]


def _as_an_offset(days_ago: float) -> str:
    """One date, written the way the records write a date in days."""
    return f"-{round(days_ago)} days"


def moved_apart(group: Sequence[Dict[str, Any]], encounters: Sequence[Dict[str, Any]],
                timeline: Any = None) -> Counter:
    """Gives each visit after the first in a same-day group its own day.

    Args:
        group: The visits sharing a date, in visit order, changed in place.
        encounters: The patient's visits.
        timeline: The patient's planned timeline, kept in step with the record.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    days = the_days_of(group, encounters)
    for encounter, day in list(zip(group, days))[1:]:
        if day is None:
            changed["left, because there was no room for another day"] += 1
            continue
        metadata = encounter["metadata"]
        metadata["date_offset"] = _as_an_offset(day)
        changed["given a day of its own"] += 1
        if THE_EMERGENCY_DOOR.search(_setting(encounter)) and A_LATER_LOOK.search(_written(encounter)):
            metadata["setting"] = A_REVIEW_HAPPENS_AT
            changed["a review moved out of the emergency department"] += 1
        in_step = kept_in_step(
            the_planned_event(timeline, int(metadata.get("event_index") or 0)), metadata)
        if in_step:
            changed["the plan kept in step"] += in_step
    return changed


def separated_for(encounters: Any, timeline: Any = None) -> Counter:
    """Gives every same-day pair in one patient's record two days.

    Args:
        encounters: The patient's visits, changed in place.
        timeline: The patient's planned timeline, kept in step with the record.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for group in same_day_groups(encounters):
        changed.update(moved_apart(group, encounters, timeline))
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Gives every same-day pair in one cohort two days.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(separated_for(emr.get(patient["mrn_no"]),
                                     patient.get("expected_event_timeline")))
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Let the second of two same-day visits have a day of its own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
