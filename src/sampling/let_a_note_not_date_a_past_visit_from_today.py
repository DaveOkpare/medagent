"""Stop a note dating an earlier visit from today instead of from its own day.

A clinical note is written at the visit it belongs to, so an interval in it counts from that day.
Ninety-seven notes name an earlier visit -- "well since the last visit 15 months ago", "unchanged
from the visit 51 months ago" -- and give an interval equal to **the note's own `date_offset`**,
which is the gap between today and the note rather than between the note and the visit it names.
PT000006's is the shape: a note written 420 days ago says its patient has taken his tablets "since
the last visit 15 months ago", and the visit before it is 30 days earlier.

Only ten of the hundred and seven such claims are right: five state the gap to the previous visit
and five the gap to the previous visit of the same illness. So the convention is near-uniform, and
it is still a contradiction inside each note -- a visit fourteen months old cannot describe
something fifteen months old as its own last appointment.

**The figure comes out and the clause stays.** Deriving a replacement is not safe here: the visit a
note means by "the last visit" is not decidable from the record. These patients carry many
unrelated visits days apart, so the immediately preceding one is usually for something else --
PT000062's would turn "last visit 7 weeks ago" into "yesterday", the yesterday of an eye
appointment -- and the previous visit of the same illness exists for only a handful. A clause with
no figure states nothing false, and nothing is invented, which is the whole of the repair.

Fifty further claims match neither the note's own offset nor any gap the record holds. Those are
left: each needs the record read rather than a rule, and a figure that is merely unexplained is not
a figure that is contradicted.

Usage:
    python src/sampling/let_a_note_not_date_a_past_visit_from_today.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
# The claim has to name a visit of the record. A symptom lasting three months is not a visit, and
# the note's own "Day 0 (5 months ago)" heading is the corpus stating an offset on purpose.
A_VISIT_RECALLED = re.compile(
    r"(?:last|previous|prior|preceding|earlier|the)\s+"
    r"(?:\w+\s+){0,3}?(?:visit|review|appointment|admission|consultation|clinic|encounter)\b"
    r"(\s*\(?)(\d+(?:\.\d+)?)[  \s]*(day|week|month|year)s?\s+ago(\)?)", re.I)
A_DAY_NOUGHT_HEADING = re.compile(r"Day\s*0\s*\(", re.I)
# How much of its own offset a note has to be within for the interval to be that offset restated.
# Proportional, because a claim in months cannot resolve to the day, with a floor for recent notes.
CLOSE_ENOUGH = 0.15
A_FEW_DAYS = 3.0
# A note younger than this has no room to misdate anything by a month, and its offset and the gap
# to the visit before it are too close together to tell apart.
OLD_ENOUGH_TO_TELL = 30.0
HOW_FAR_BACK_A_HEADING_REACHES = 40


def _when(encounter: Dict[str, Any]) -> Optional[float]:
    """How many days ago a visit happened, as a positive number."""
    days = days_ago(str(encounter["metadata"].get("date_offset") or ""))
    return None if days is None else abs(days)


def the_gaps_behind(encounters: List[Dict[str, Any]], when: float) -> List[float]:
    """How long before one day each earlier visit of the record was.

    Args:
        encounters: The patient's visits.
        when: How many days ago the visit in hand was.

    Returns:
        Those gaps, in days.
    """
    behind = [_when(one) for one in encounters]
    return [day - when for day in behind if day is not None and day > when]


def it_restates_the_notes_own_offset(said: float, when: float, gaps: List[float]) -> bool:
    """Whether an interval is the note's own offset rather than a gap the record holds.

    Args:
        said: How many days back the claim places the visit it names.
        when: How many days ago the note was written.
        gaps: How long before it each earlier visit was.

    Returns:
        `True` where the claim matches the note's own age and no gap behind it.
    """
    def near(figure: float, target: float) -> bool:
        return abs(figure - target) <= max(A_FEW_DAYS, target * CLOSE_ENOUGH)

    return near(said, when) and not any(near(said, gap) for gap in gaps)


def the_span_to_cut(said: re.Match) -> Tuple[int, int]:
    """Where the interval sits in a passage, brackets and the space before it included.

    Args:
        said: The match over the claim.

    Returns:
        The start and end of the text to remove.
    """
    return said.start(1), said.end(4)


def the_interval_dropped(passage: str, when: float, gaps: List[float]) -> Tuple[str, int]:
    """Take the figure out of every claim in a passage that counts from today, in place of a rewrite.

    Args:
        passage: The passage as it stands.
        when: How many days ago the note was written.
        gaps: How long before it each earlier visit of the record was.

    Returns:
        The passage with those figures removed, and how many came out.
    """
    dropped = 0
    for said in reversed(tuple(A_VISIT_RECALLED.finditer(passage))):
        looking_back = passage[max(0, said.start() - HOW_FAR_BACK_A_HEADING_REACHES):said.end()]
        if A_DAY_NOUGHT_HEADING.search(looking_back):
            continue
        figure = float(said.group(2)) * DAYS_IN[said.group(3).lower()]
        if not it_restates_the_notes_own_offset(figure, when, gaps):
            continue
        start, end = the_span_to_cut(said)
        passage = f"{passage[:start]}{passage[end:]}"
        dropped += 1
    return passage, dropped


def the_note_settled(encounter: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Drop every interval in one visit's note that counts from today, in place.

    Args:
        encounter: The visit, whose note is corrected in place.
        encounters: The patient's visits, read for the gaps behind this one.

    Returns:
        How many figures came out.
    """
    when = _when(encounter)
    if when is None or when < OLD_ENOUGH_TO_TELL:
        return 0
    gaps = the_gaps_behind(encounters, when)
    note = (encounter.get("note") or {}).get("note") or {}
    dropped = 0
    for field, value in note.items():
        if not isinstance(value, str):
            continue
        settled, took = the_interval_dropped(value, when, gaps)
        if took:
            note[field] = settled
            dropped += took
    return dropped


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's notes."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    dropped = 0
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        for encounter in encounters:
            dropped += the_note_settled(encounter, encounters)
    if dropped and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"an interval counted from today rather than from the note": dropped} if dropped else {}


def main() -> None:
    """Let no note date an earlier visit from today."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
