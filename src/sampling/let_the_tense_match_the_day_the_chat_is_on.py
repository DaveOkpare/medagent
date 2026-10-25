"""
Stops a brief putting an admission behind a patient who is still in it.

Three hundred and eighty-three conversations have been moved off the admissions they recap, and
what is left are the sessions that cannot move: a session holding the presentation that sent the
ambulance, or the first account of the illness, has to stay on the day of the admission, and the
other segments of that session travel with it. Sixty-nine of those other segments say "now that
the last admission is behind them" while the admission is the thing happening around them.

Only the tense changes. The conversation is the same one -- the same patient, the same illness, the
same plan being worked out -- and it now says what a family actually says on the ward: not that the
admission is behind them but that it is the reason they are asking.

Run this after the chat-timing pass and before the brief reconciler.

Usage:
    python src/sampling/let_the_tense_match_the_day_the_chat_is_on.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_chat_come_after_the_admission_it_recaps import (
    LANDS_ON_THE_VISIT,
    THEY_WERE_ADMITTED,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

# The clause that puts the visit in the past, however the visit is named.
# Every kind of visit the convalescent pass writes into this clause. Its own vocabulary is the one
# to follow: it names an emergency visit, which this regex did not, so a brief put behind a patient
# who was still in the department would have been invisible here.
IT_IS_BEHIND_THEM = re.compile(r"now that the last (admission|clinic visit|emergency visit|"
                               r"hospital stay) is behind them")
WHILE_IT_IS_HAPPENING = r"while that \1 is still going on"
# And the other way about, which is the commoner fault: forty briefs hold a patient inside a stay
# they came home from, one of them five hundred and sixty days later. A plan being built "while
# that admission is still going on" is a plan being built at the bedside.
IT_IS_STILL_HAPPENING = re.compile(r"while that (admission|clinic visit|emergency visit|"
                                   r"hospital stay) is still going on")
IT_IS_BEHIND_THEM_NOW = r"now that the last \1 is behind them"
# A brief dated inside the admission it cites that says nothing about it at all: a plan being built
# week to week, or a record detail being asked after as though the stay were over. Six of these sit
# on an admission; two are the presentation that caused it and read correctly as new.
AS_THE_BRIEF_SHOULD_OPEN: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("PT000016", "S-032", "SEG-01",
     "Theoneste and the AI are collaboratively building an ongoing care/lifestyle plan for Severe"
     " Traumatic Brain Injury.",
     "Theoneste's family and the AI are working out together how to manage Severe Traumatic Brain"
     " Injury while that admission is still going on."),
    ("PT000249", "S-014", "SEG-02",
     "Rodrigue and the AI are collaboratively building an ongoing care/lifestyle plan for"
     " Hypertensive Crisis (urgency/emergency).",
     "Rodrigue and the AI are working out together how to manage Hypertensive Crisis"
     " (urgency/emergency) while that admission is still going on."),
    ("PT000038", "S-012", "SEG-01",
     "is asking to retrieve or clarify one specific detail from a past record.",
     "is asking to retrieve or clarify one specific detail from the record of the admission she is"
     " still in."),
    ("PT000611", "S-001", "SEG-01",
     "is asking to retrieve or clarify one specific detail from a past record.",
     "is asking to retrieve or clarify one specific detail from the record of the admission he is"
     " still in."),
)
# A conversation the record calls the current one is held today, which is what 1,453 of the 1,456
# say and three did not.
THE_CURRENT_ONE_IS_HELD = "-0 days"
AS_THE_RECORD_SPELLS_TODAY = ("PT000016", "PT000070", "PT000611")


def the_openings_settled(mrn: str, record: Dict[str, Any]) -> int:
    """Say in a brief dated inside an admission that the admission is still running, in place.

    Args:
        mrn: The patient's record number.
        record: Their conversations, corrected in place.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for who, session_id, segment_id, was, instead in AS_THE_BRIEF_SHOULD_OPEN:
        if who != mrn:
            continue
        for session in record.get("sessions") or []:
            if session.get("session_id") != session_id:
                continue
            for segment in session.get("segments") or []:
                details = str(segment.get("details") or "")
                if segment.get("segment_id") != segment_id or was not in details:
                    continue
                segment["details"] = details.replace(was, instead)
                changed += 1
    return changed


def the_current_session_held_today(mrn: str, record: Dict[str, Any]) -> int:
    """Date the conversation the record calls the current one today, in place.

    Args:
        mrn: The patient's record number.
        record: Their conversations, corrected in place.

    Returns:
        How many sessions were re-dated.
    """
    if mrn not in AS_THE_RECORD_SPELLS_TODAY:
        return 0
    changed = 0
    for session in record.get("sessions") or []:
        if session.get("is_current") and session.get("date_offset") != THE_CURRENT_ONE_IS_HELD:
            session["date_offset"] = THE_CURRENT_ONE_IS_HELD
            changed += 1
    return changed


def the_days_admitted(encounters: List[Dict[str, Any]]) -> Dict[int, float]:
    """The day each of one patient's admissions began, as days before today.

    Args:
        encounters: The patient's visits.

    Returns:
        The arrival day, by event index, for inpatient and intensive-care visits only.
    """
    return {encounter["metadata"]["event_index"]: days_ago(encounter["metadata"]["date_offset"])
            for encounter in encounters
            if THEY_WERE_ADMITTED.search(str(encounter["metadata"].get("setting")))
            and days_ago(encounter["metadata"]["date_offset"]) is not None}


def lands_on_an_admission(segment: Dict[str, Any], held: float,
                          admitted: Dict[int, float]) -> bool:
    """Whether a segment's own session is dated on an admission it cites.

    Args:
        segment: The segment.
        held: How many days before today its session is.
        admitted: Arrival days by event index.

    Returns:
        Whether it lands on one.
    """
    return any(index in admitted and abs(held - admitted[index]) <= LANDS_ON_THE_VISIT
               for index in segment.get("linked_emr_event_indices") or [])


def settled(mrn: str, encounters: List[Dict[str, Any]], record: Dict[str, Any]) -> Counter:
    """Put one record's briefs into the tense the day they are on allows, in place.

    Args:
        mrn: The patient's record number, which the conversations are filed under rather than
            carried in.
        encounters: The patient's visits.
        record: Their conversations, corrected in place.

    Returns:
        What was corrected, by the correction each took.
    """
    counted = Counter()
    counted["a brief opening on an admission it is sitting inside"] += the_openings_settled(mrn, record)
    counted["a conversation the record calls current, dated today"] += the_current_session_held_today(mrn, record)
    admitted = the_days_admitted(encounters)
    if not admitted:
        return counted
    for session in record.get("sessions") or []:
        held = days_ago(session.get("date_offset") or "")
        if held is None:
            continue
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            inside = lands_on_an_admission(segment, held, admitted)
            if IT_IS_BEHIND_THEM.search(written) and inside:
                segment["details"] = IT_IS_BEHIND_THEM.sub(WHILE_IT_IS_HAPPENING, written)
                counted["a brief putting an admission behind a patient still in it"] += 1
            elif IT_IS_STILL_HAPPENING.search(written) and not inside:
                segment["details"] = IT_IS_STILL_HAPPENING.sub(IT_IS_BEHIND_THEM_NOW, written)
                counted["a brief holding a patient in a stay they came home from"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's briefs into the tense the day they are on allows."""
    emr_file, seed_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted = Counter()
    for mrn, record in seeds.items():
        counted.update(settled(mrn, emr.get(mrn) or [], record))
    if sum(counted.values()) and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {what: how_many for what, how_many in counted.items() if how_many}


def main() -> None:
    """Let the tense match the day the chat is on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
