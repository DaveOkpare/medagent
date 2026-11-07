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

Thirty-seven further claims match neither the note's own offset nor any gap the record holds, and
those lose their figures too: the clause reads true without one, and no replacement is derivable
for the same reason. What is left standing is legitimate rather than unchecked -- sixteen claims
reach further back than the record's own first visit, which the chart cannot verify or deny, and
thirteen sit in records with no earlier visit at all.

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
# "Presentation" and "last seen" belong here as much as "visit": PT000311 dates its own attendance
# as "On presentation (approximately 8 months ago)" and PT000162's recap says "last seen 1 month
# ago", and a first reading that asked for a noun like "visit" missed eleven of these.
A_VISIT_RECALLED = re.compile(
    r"(?:"
    r"(?:last|previous|prior|preceding|earlier|the)\s+(?:\w+\s+){0,3}?"
    r"(?:visit|review|appointment|admission|consultation|clinic|encounter|presentation|"
    r"attendance|discharge)\b"
    r"|(?:last|previously|first)\s+(?:seen|reviewed|attended|assessed|presented)"
    r"|on\s+presentation"
    r")"
    r"(\s*\(?(?:approximately|about|around)?\s*)"
    r"(\d+(?:\.\d+)?)[  \s]*(day|week|month|year)s?\s+ago(\)?)", re.I)
A_DAY_NOUGHT_HEADING = re.compile(r"Day\s*0\s*\(", re.I)
# A clause that is nothing but a verb -- "last seen 1 month ago" -- has no subject left once the
# interval goes, so the clause goes with it and so does the comma that introduced it. A clause with
# a noun in it stands on its own: "On presentation, the patient reported" still reads.
A_CLAUSE_THAT_IS_ONLY_A_VERB = re.compile(
    r"(?:last|previously|first)\s+(?:seen|reviewed|attended|assessed|presented)\s*$", re.I)
AS_A_CLAUSE_IS_INTRODUCED = ", "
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


def it_matches_no_gap_the_record_holds(said: float, gaps: List[float]) -> bool:
    """Whether a claim names an interval no gap between the record's own visits accounts for.

    A figure that is merely unexplained is not one the record contradicts, so these were left alone
    at first and are dropped now for the same reason the contradicted ones were: the clause reads
    true without the figure, and no replacement is derivable, because the visit a note means by
    "the last visit" is not decidable in a record whose patients carry many unrelated visits days
    apart.

    Two readings are legitimate and excluded. A record with nothing before this visit cannot be
    contradicted by a claim about an earlier one, and a claim reaching further back than the
    record's own first visit is unverifiable rather than wrong -- the chart does not go that far.

    Args:
        said: How many days back the claim places the visit it names.
        gaps: How long before this visit each earlier visit of the record was.

    Returns:
        Whether the record accounts for the figure nowhere.
    """
    if not gaps or said > max(gaps):
        return False
    return not any(abs(said - gap) <= max(A_FEW_DAYS, gap * CLOSE_ENOUGH) for gap in gaps)


def the_span_to_cut(said: "re.Match[str]", passage: str) -> Tuple[int, int]:
    """Where the interval sits in a passage, and how much of its clause goes with it.

    Args:
        said: The match over the claim.
        passage: The passage the claim was found in.

    Returns:
        The start and end of the text to remove.
    """
    start, end = said.start(1), said.end(4)
    if not A_CLAUSE_THAT_IS_ONLY_A_VERB.search(passage[said.start():said.start(1)]):
        return start, end
    start = said.start()
    while start and passage[start - 1] in AS_A_CLAUSE_IS_INTRODUCED:
        start -= 1
    return start, end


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
        if not (it_restates_the_notes_own_offset(figure, when, gaps)
                or it_matches_no_gap_the_record_holds(figure, gaps)):
            continue
        start, end = the_span_to_cut(said, passage)
        passage = f"{passage[:start]}{passage[end:]}"
        dropped += 1
    return passage, dropped


def the_recap_of(patient: Dict[str, Any], index: Any) -> Optional[Dict[str, Any]]:
    """The planned timeline entry summarising one visit.

    Args:
        patient: The patient.
        index: The visit's event index.

    Returns:
        That entry, or `None` where the timeline holds none for the visit.
    """
    return next((entry for entry in patient.get("expected_event_timeline") or ()
                 if entry.get("event_index") == index), None)


def the_note_settled(encounter: Dict[str, Any], encounters: List[Dict[str, Any]],
                     patient: Dict[str, Any]) -> int:
    """Drop every interval in one visit's note and recap that counts from today, in place.

    A recap carries the same claim: two of them say a visit a month old was "last seen 1 month
    ago". A recap that changes leaves the briefs quoting it stale, so
    `let_a_brief_quote_the_visit_it_cites` runs after this pass.

    Args:
        encounter: The visit, whose note is corrected in place.
        encounters: The patient's visits, read for the gaps behind this one.
        patient: The patient, whose recap of this visit is corrected in place.

    Returns:
        How many figures came out.
    """
    when = _when(encounter)
    if when is None or when < OLD_ENOUGH_TO_TELL:
        return 0
    gaps = the_gaps_behind(encounters, when)
    written = [(encounter.get("note") or {}).get("note") or {}]
    recap = the_recap_of(patient, encounter["metadata"].get("event_index"))
    if recap is not None:
        written.append(recap)
    dropped = 0
    for holder in written:
        for field, value in tuple(holder.items()):
            if not isinstance(value, str):
                continue
            settled, took = the_interval_dropped(value, when, gaps)
            if took:
                holder[field] = settled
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
            dropped += the_note_settled(encounter, encounters, patient)
    if dropped and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return {"an interval the record does not account for": dropped} if dropped else {}


def main() -> None:
    """Let no note date an earlier visit from today."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
