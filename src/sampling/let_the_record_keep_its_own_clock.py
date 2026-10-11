"""
Keeps a record's sense of time to its own clock.

Two ways the corpus tells the time have leaked out of it.

Sixty-seven passages in twenty-one records give a calendar date: "Day 1 (08-Sep-2026)", "presents on
Day 0 (09/2025)", "her daughter reported on 26-April-2026". Every other date in the corpus is an
offset from today -- "-8 weeks", "Day 3" -- which is what lets the whole thing be read at any time
and lets a patient's age, a gestation and a drug course be worked out from it. A hard date fixes the
corpus to a year, contradicts the offsets around it, and in these notes is written with a
non-breaking hyphen, which is why the viewer's own date check never saw it. The offsets stay and the
dates go: a day label beside a date already says everything the date said.

Ten conversations are dated more than seven hundred and twenty days ago, up to five years, in records
whose other conversations all sit inside that window. Nine are on patients the dispersals created,
which place a conversation beside the visit it came with however old that visit is.

The whole record moves, not the conversation. Moving the conversation alone was the first thing
tried, and it strands the conversation from the visit it is about: four records then held a chat
revisiting an acute illness from three years earlier, which is a worse thing to say than a chat
dated five years ago. So every visit and every conversation shifts by the one amount that brings
the oldest conversation inside the window, which leaves every gap inside the record as it was. A
record that cannot move that far without pushing its most recent visit into the future does not
move at all, and keeps its old conversation.

Everything that carries a date moves together: the visit, the conversation and the planned event the
visit was built from. Moving the visit and leaving the plan behind is the same fault one layer down,
and the viewer calls it `date_drift`.

Usage:
    python src/sampling/let_the_record_keep_its_own_clock.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# What each layer of a record calls the day a thing happened.
A_DATE_IS_CALLED = ("date_offset", "planned_date_offset")

# Every separator a date in this corpus is written with, the non-breaking hyphen among them.
A_SEPARATOR = r"[\s‐‑‒–—/-]"
A_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
A_CALENDAR_DATE = rf"\b\d{{1,2}}{A_SEPARATOR}{A_MONTH}{A_SEPARATOR}\d{{2,4}}\b|\b\d{{1,2}}/20\d{{2}}\b"
# A date used as the whole of a time reference needs words in its place, not deleting.
ON_A_CALENDAR_DATE = re.compile(rf"\bon\s+(?:{A_CALENDAR_DATE})", re.I)
WHEN_IT_HAPPENED_INSTEAD = "at that visit"
# A span of two dates, which goes together or leaves half a span behind.
A_SPAN_OF_DATES = re.compile(rf"(?:{A_CALENDAR_DATE})\s*(?:to|through|[–—-])\s*"
                             rf"(?:{A_CALENDAR_DATE})", re.I)
A_DATE_ON_ITS_OWN = re.compile(A_CALENDAR_DATE, re.I)
# What a deleted date leaves behind: an opened bracket with its comma, an empty bracket, a doubled
# space, a space before punctuation, and a day label stranded in brackets at the start of a line.
TIDIED = (
    (re.compile(r"\(\s*[,;]?\s*"), "("),
    (re.compile(r"\s*[,;]?\s*\)"), ")"),
    (re.compile(r"\(\s*\)\s*"), ""),
    (re.compile(r"[ \t]{2,}"), " "),
    (re.compile(r"\s+([,.;:])"), r"\1"),
    (re.compile(r"^\s*\(\s*(Day[^)]{1,24})\)"), r"\1"),
    (re.compile(r"^[ \t]+"), ""),
)

# How far back the corpus models a conversation, and where one outside that window goes instead.
A_CONVERSATION_IS_WITHIN_DAYS = 720.0
AND_MOVES_NO_FURTHER_BACK_THAN = 700.0
# Where a record cannot shift far enough -- it has visits too recent to push into the future --
# the stray conversation moves on its own instead. It keeps its place in the order, and it keeps
# its citations only if they stay close enough to still be the visit it is about: the viewer calls
# a look-back at an acute illness more than two years old a `stale_acute_link`.
A_CITATION_STAYS_WITHIN_DAYS = 720.0


def without_calendar_dates(written: str) -> str:
    """One passage with its calendar dates taken out and the day labels left standing.

    Args:
        written: The passage.

    Returns:
        The passage, telling the time the way the rest of the corpus does.
    """
    settled = ON_A_CALENDAR_DATE.sub(WHEN_IT_HAPPENED_INSTEAD, written)
    settled = A_SPAN_OF_DATES.sub("", settled)
    settled = A_DATE_ON_ITS_OWN.sub("", settled)
    if settled == written:
        # Nothing here was a date, so the tidying below has nothing to tidy and would only go
        # reformatting whitespace in a thousand passages that were never about this.
        return written
    for leftover, instead in TIDIED:
        settled = leftover.sub(instead, settled)
    return settled


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where a date is spelled out."""
    return (encounter.get("note") or {}).get("note") or {}


def dates_taken_out(encounters: List[Dict[str, Any]]) -> int:
    """Take every calendar date out of a record's prose, in place.

    Args:
        encounters: The patient's visits.

    Returns:
        How many passages were rewritten.
    """
    rewritten = 0
    for encounter in encounters:
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := without_calendar_dates(written)) != written:
                _notes_of(encounter)[section] = settled
                rewritten += 1
    return rewritten


def _everything_dated(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                      record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every part of a record that carries a date, which all move together or not at all."""
    return ([encounter.get("metadata") or {} for encounter in encounters]
            + list(record.get("sessions") or [])
            + list(patient.get("expected_event_timeline") or []))


def _the_date_on(holder: Dict[str, Any]) -> Optional[str]:
    """Which of the names a date goes by this part of a record uses."""
    return next((field for field in A_DATE_IS_CALLED if holder.get(field)), None)


def the_shift_that_brings_it_inside(encounters: List[Dict[str, Any]],
                                    record: Dict[str, Any]) -> float:
    """How far a whole record moves to bring its oldest conversation inside the window.

    Args:
        encounters: The patient's visits.
        record: The patient's conversations.

    Returns:
        The shift in days, or zero where none is needed or none is possible.
    """
    held = _when_each_thing_happened(encounters, record)
    if not held or max(held) <= A_CONVERSATION_IS_WITHIN_DAYS:
        return 0.0
    wanted = max(held) - AND_MOVES_NO_FURTHER_BACK_THAN
    # Nothing may be shifted into the future, so the most recent thing on file sets the limit.
    return wanted if wanted <= min(held) else 0.0


def _when_each_thing_happened(encounters: List[Dict[str, Any]],
                              record: Dict[str, Any]) -> List[float]:
    """How many days ago each of a record's visits and conversations was."""
    offsets = [str((encounter.get("metadata") or {}).get("date_offset") or "")
               for encounter in encounters]
    offsets += [str(session.get("date_offset") or "") for session in record.get("sessions") or []]
    return [days for offset in offsets if (days := parse_date_offset_days_ago(offset)) is not None]


def brought_inside_the_window(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                              record: Dict[str, Any]) -> int:
    """Shift a whole record forward until its oldest conversation is inside the window, in place.

    Args:
        patient: The patient, whose planned timeline shifts with the visits it planned.
        encounters: The patient's visits.
        record: The patient's conversations.

    Returns:
        How many dates were moved.
    """
    shift = the_shift_that_brings_it_inside(encounters, record)
    if not shift:
        return 0
    moved = 0
    for holder in _everything_dated(patient, encounters, record):
        field = _the_date_on(holder)
        when = parse_date_offset_days_ago(str(holder.get(field) or "")) if field else None
        if when is None:
            continue
        holder[field] = f"-{max(0.0, when - shift):g} days"
        moved += 1
    return moved


def the_conversation_outside_the_window(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The one conversation a record holds beyond the window, where it holds exactly one.

    Args:
        record: The patient's conversations.

    Returns:
        The session, or `None` where none is outside the window or more than one is.
    """
    outside = [session for session in record.get("sessions") or []
               if (when := parse_date_offset_days_ago(str(session.get("date_offset") or "")))
               is not None and when > A_CONVERSATION_IS_WITHIN_DAYS]
    return outside[0] if len(outside) == 1 else None


def may_move_on_its_own(session: Dict[str, Any], record: Dict[str, Any],
                        encounters: List[Dict[str, Any]]) -> bool:
    """Whether one conversation can be brought inside the window without stranding anything.

    Args:
        session: The conversation to move.
        record: The patient's conversations, read for the order the move has to keep.
        encounters: The patient's visits, read for how far its citations would then reach back.

    Returns:
        Whether the move is safe to make.
    """
    others = [when for other in record.get("sessions") or [] if other is not session
              if (when := parse_date_offset_days_ago(str(other.get("date_offset") or "")))
              is not None]
    if others and max(others) >= AND_MOVES_NO_FURTHER_BACK_THAN:
        return False
    cited = {(encounter.get("metadata") or {}).get("event_index"): when
             for encounter in encounters
             if (when := _when_a_visit_happened(encounter)) is not None}
    reaches = [cited[index] - AND_MOVES_NO_FURTHER_BACK_THAN
               for segment in session.get("segments") or []
               for index in segment.get("linked_emr_event_indices") or [] if index in cited]
    return all(reach <= A_CITATION_STAYS_WITHIN_DAYS for reach in reaches)


def _when_a_visit_happened(encounter: Dict[str, Any]) -> Optional[float]:
    """How many days ago a visit happened."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset")
                                          or ""))


def brought_inside_on_its_own(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                              record: Dict[str, Any]) -> int:
    """Move one stray conversation to the edge of the window, in place.

    Args:
        patient: The patient, whose record this is.
        encounters: The patient's visits.
        record: The patient's conversations, corrected in place.

    Returns:
        How many conversations were moved.
    """
    if the_shift_that_brings_it_inside(encounters, record):
        return 0
    session = the_conversation_outside_the_window(record)
    if session is None or not may_move_on_its_own(session, record, encounters):
        return 0
    session["date_offset"] = f"-{AND_MOVES_NO_FURTHER_BACK_THAN:g} days"
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Keep one cohort's records to the corpus's own clock."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    passages = sum(dates_taken_out(encounters) for encounters in emr.values())
    moved = sum(brought_inside_the_window(patient, emr.get(patient["mrn_no"]) or [],
                                          seeds.get(patient["mrn_no"]) or {})
                for patient in patients)
    alone = sum(brought_inside_on_its_own(patient, emr.get(patient["mrn_no"]) or [],
                                          seeds.get(patient["mrn_no"]) or {})
                for patient in patients)
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seed_file, seeds)
    return {"dates taken out": passages, "dates shifted inside the window": moved,
            "conversations moved on their own": alone}


def main() -> None:
    """Let every record keep to the corpus's own clock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
