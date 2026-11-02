"""
Moves a conversation about an admission to a day after the patient came home from it.

Five hundred and ninety-one sessions are dated within a day of an inpatient or intensive-care
visit they cite, and many of them recap it in the past tense: "now that the last admission is
behind them". A patient on the ward is not messaging a clinic assistant about the ward round she
is on, and a five-night stay dated to the same month as the chat that follows it cannot be told
apart at all, because two thirds of sessions carry a month-level offset and a month swallows the
stay.

So each of those sessions is given a day-level offset placed after the discharge it talks about.
The stay's length is read from the planned summary that states it -- "Stayed 5 nights" -- and the
chat lands between three days and three weeks after the patient got home, spread by the visit's
own index so that a cohort of post-discharge conversations does not pile onto one day. The move is
bounded by the sessions either side of it in the record, so the order of a patient's conversations
is unchanged, and a session with no room between its neighbours is left where it is and reported.
A move that would still overtake a neighbour -- which happens where that neighbour shares the
admission's own month-level offset and so reads as being inside the stay -- is undone for the same
reason: the first session of a record is the one given no tool for recalling past conversations,
and a booking's diary is seeded from the day its session falls on.

A dispatch or a first presentation in the session only holds it where it is when it cites the
admission in question. A session of four segments routinely carries a dispatch about something
else, and that dispatch says nothing about where the care plan beside it belongs -- a hundred and
eight recapping conversations were pinned inside the admission they recap by a dispatch that cited
nothing at all.

Nothing about the conversation changes: the segments, the briefs and the citations are the same
ones, held a fortnight later. Run the segment clock after this, because the weekday and the clock
time of every moved session follow its new date.

Usage:
    python src/sampling/let_the_chat_come_after_the_admission_it_recaps.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from semantic_checks import same_condition

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

THEY_WERE_ADMITTED = re.compile(r"Inpatient|ICU|Intensive", re.I)
HOW_MANY_NIGHTS = re.compile(r"Stayed (\d+) nights?")
# A stay whose summary does not say how long it was still took the few nights an admission takes.
A_STAY_LASTS = 5
# The chat happens once she is home and has had time to wonder about something.
AT_LEAST_THIS_LONG_AFTER = 3
AND_AT_MOST = 21
# A session is read as landing on the visit when it is dated inside a day of it.
LANDS_ON_THE_VISIT = 1.0
# A conversation that sent the ambulance, or that brings the illness for the first time, belongs
# where it is: it caused the admission rather than recapping it, and moving it a fortnight later
# would leave a dispatch with no admission after it and a first presentation of something the
# record already holds.
IT_CAUSED_THE_ADMISSION = "EMERGENCY_DISPATCH"
IT_BRINGS_SOMETHING_NEW = ("New Case Presentation", "New Presentation")


def it_recaps_rather_than_causes(session: Dict[str, Any],
                                 about: Optional[str] = None,
                                 landed_on: Optional[int] = None) -> bool:
    """Whether a session looks back on the admission rather than sending the patient to it.

    A dispatch or a first presentation only holds the session where it is when it is about the
    admission in question -- either by citing it, or by presenting the illness it was for. A
    session of four segments routinely carries a dispatch about something else, and that dispatch
    says nothing about where the care plan beside it belongs: a hundred and eight recapping
    conversations were pinned inside the admission they recap by a dispatch for an unrelated
    illness.

    Args:
        session: The session.
        about: What the admission the session is dated inside was for, where it is known. Without
            it, any causing segment holds the session, as before.
        landed_on: That admission's event index, where it is known.

    Returns:
        Whether it may be moved.
    """
    for segment in session.get("segments") or []:
        caused = (str(segment.get("expected_outcome")) == IT_CAUSED_THE_ADMISSION
                  or str(segment.get("discussion_type")).startswith(IT_BRINGS_SOMETHING_NEW))
        if not caused:
            continue
        if about is None:
            return False
        if landed_on in (segment.get("linked_emr_event_indices") or []):
            return False
        if same_condition(str(segment.get("specific_condition_name") or ""), about):
            return False
    return True


def the_stay_lengths_of(patient: Dict[str, Any]) -> Dict[int, int]:
    """How many nights each of one patient's admissions lasted.

    Args:
        patient: The patient, whose planned summaries state the length where they know it.

    Returns:
        Nights, by event index.
    """
    nights = {}
    for entry in patient.get("expected_event_timeline") or []:
        stated = HOW_MANY_NIGHTS.search(str(entry.get("encounter_summary") or ""))
        nights[entry.get("event_index")] = int(stated.group(1)) if stated else A_STAY_LASTS
    return nights


def the_admissions_of(encounters: List[Dict[str, Any]],
                      nights: Dict[int, int]) -> Dict[int, Tuple[float, float]]:
    """The days each of one patient's admissions began and ended, as days before today.

    Args:
        encounters: The patient's visits.
        nights: How many nights each stay lasted, by event index.

    Returns:
        (arrival, discharge) by event index, for inpatient and intensive-care visits only.
    """
    stays = {}
    for encounter in encounters:
        metadata = encounter["metadata"]
        if not THEY_WERE_ADMITTED.search(str(metadata.get("setting"))):
            continue
        arrived = days_ago(metadata["date_offset"])
        if arrived is not None:
            index = metadata["event_index"]
            stays[index] = (arrived, arrived - nights.get(index, A_STAY_LASTS))
    return stays


def what_it_lands_on(session: Dict[str, Any],
                     stays: Dict[int, Tuple[float, float]]) -> Optional[float]:
    """The discharge day of the admission a session is dated on top of.

    A session lands on the stay when it falls inside a day of the arrival, which is how the
    corpus dates them, or anywhere between the arrival and the discharge.

    Args:
        session: The session.
        stays: (arrival, discharge) by event index.

    Returns:
        The discharge day of the most recent such admission, or `None` if the session is clear of
        all of them.
    """
    held = days_ago(session.get("date_offset") or "")
    if held is None:
        return None
    landed = [discharge for segment in session.get("segments") or []
              for index in segment.get("linked_emr_event_indices") or []
              if index in stays
              for arrival, discharge in (stays[index],)
              if discharge - LANDS_ON_THE_VISIT <= held <= arrival + LANDS_ON_THE_VISIT]
    return min(landed) if landed else None


def what_the_admission_was_for(encounters: List[Dict[str, Any]],
                               index: Optional[int]) -> Optional[str]:
    """What one admission was for, as the record names it.

    Args:
        encounters: The patient's visits.
        index: The admission's event index, or `None`.

    Returns:
        Its linked condition, its first diagnosis where it has none, or `None` for no index.
    """
    if index is None:
        return None
    for encounter in encounters:
        metadata = encounter["metadata"]
        if metadata["event_index"] != index:
            continue
        named = str(metadata.get("linked_condition") or "")
        if named:
            return named
        found = metadata.get("diagnoses") or [{}]
        return str(found[0].get("name") or "")
    return None


def which_admission_it_lands_on(session: Dict[str, Any],
                                stays: Dict[int, Tuple[float, float]]) -> Optional[int]:
    """The event index of the admission a session is dated on top of.

    Args:
        session: The session.
        stays: (arrival, discharge) by event index.

    Returns:
        The index of the admission whose discharge is nearest today, or `None` where the session is
        clear of all of them.
    """
    held = days_ago(session.get("date_offset") or "")
    if held is None:
        return None
    landed = [(discharge, index) for segment in session.get("segments") or []
              for index in segment.get("linked_emr_event_indices") or []
              if index in stays
              for arrival, discharge in (stays[index],)
              if discharge - LANDS_ON_THE_VISIT <= held <= arrival + LANDS_ON_THE_VISIT]
    return min(landed)[1] if landed else None


def how_long_after(session: Dict[str, Any]) -> int:
    """How many days after the discharge this session happens.

    Spread by the session's own identifier rather than fixed, so that a cohort of post-discharge
    conversations does not land on a single day.

    Args:
        session: The session.

    Returns:
        A number of days between the minimum and the maximum interval.
    """
    digits = re.sub(r"\D", "", str(session.get("session_id") or "0")) or "0"
    spread = AND_AT_MOST - AT_LEAST_THIS_LONG_AFTER
    return AT_LEAST_THIS_LONG_AFTER + int(digits) * 7 % (spread + 1)


def the_room_around(sessions: List[Dict[str, Any]], position: int, discharge: float) -> float:
    """The most recent day a session may take without overtaking a conversation that is already
    clear of the admission.

    Sessions still dated inside the stay are no bound at all, because they are the ones being
    moved, and the corpus already holds four hundred and ninety-one records whose sessions share
    an offset, so landing on the same day as a neighbour is not a new kind of thing.

    Args:
        sessions: The patient's sessions, most distant first.
        position: Which one is moving.
        discharge: The day the stay ended.

    Returns:
        The smallest number of days before today the session may take.
    """
    already_clear = [days_ago(entry.get("date_offset") or "")
                     for entry in sessions[position + 1:]]
    return max((held for held in already_clear
                if held is not None and held < discharge - AT_LEAST_THIS_LONG_AFTER),
               default=0.0)


def it_overtakes_a_neighbour(sessions: List[Dict[str, Any]], position: int) -> bool:
    """Whether the session at one position now falls outside the order its list describes.

    Args:
        sessions: The patient's sessions, most distant first.
        position: Which one has just been given a new day.

    Returns:
        Whether it now sits before the session listed ahead of it or after the one behind.
    """
    held = days_ago(sessions[position].get("date_offset") or "")
    if held is None:
        return False
    before = days_ago(sessions[position - 1].get("date_offset") or "") if position else None
    after = (days_ago(sessions[position + 1].get("date_offset") or "")
             if position + 1 < len(sessions) else None)
    return ((before is not None and held > before)
            or (after is not None and held < after))


def the_session_moved(session: Dict[str, Any], discharge: float, nearest: float) -> Optional[int]:
    """Put one session on a day after the discharge it recaps, in place.

    Args:
        session: The session, corrected in place.
        discharge: The day the stay it recaps ended.
        nearest: The most recent day it may take.

    Returns:
        The new offset in days, or `None` when the discharge leaves no room before today.
    """
    latest = discharge - AT_LEAST_THIS_LONG_AFTER
    if latest <= 0:
        return None
    settled_on = max(min(discharge - how_long_after(session), latest), min(nearest, latest))
    session["date_offset"] = f"-{max(int(round(settled_on)), 1)} days"
    return max(int(round(settled_on)), 1)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Move one patient's post-admission conversations off the admission, in place.

    Args:
        patient: The patient, whose summaries state how long each stay was.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        A tally of what moved and what could not.
    """
    stays = the_admissions_of(encounters, the_stay_lengths_of(patient))
    if not stays:
        return {}
    sessions = record.get("sessions") or []
    counted: Dict[str, int] = {"a chat moved to after the admission it recaps": 0,
                               "a chat whose admission ended too recently to move it": 0}
    for position, session in enumerate(sessions):
        landed_on = what_it_lands_on(session, stays)
        if landed_on is None:
            continue
        landed_index = which_admission_it_lands_on(session, stays)
        if not it_recaps_rather_than_causes(
                session, what_the_admission_was_for(encounters, landed_index), landed_index):
            counted["a chat that sent the ambulance, left where it is"] = counted.get(
                "a chat that sent the ambulance, left where it is", 0) + 1
            continue
        held = session.get("date_offset")
        moved = the_session_moved(session, landed_on,
                                  the_room_around(sessions, position, landed_on))
        if moved is not None and it_overtakes_a_neighbour(sessions, position):
            session["date_offset"] = held
            counted["a chat that cannot move without reordering the record"] = counted.get(
                "a chat that cannot move without reordering the record", 0) + 1
            continue
        counted["a chat moved to after the admission it recaps" if moved is not None
                else "a chat whose admission ended too recently to move it"] += 1
    # The list is put back into the order its dates describe, for the two records that were
    # already out of order before anything moved -- which is why this runs whether or not this
    # record changed. A move that would itself reorder the list is refused above instead, because
    # something does refer to a session by its position: `rebuild_session_tool_list` gives the
    # first session of a record no `recall_past_conversations`, having nothing to recall, and a
    # booking's diary is seeded from the day its own session falls on.
    sessions.sort(key=lambda entry: -(days_ago(entry.get("date_offset") or "") or 0.0))
    return {name: how_many for name, how_many in counted.items() if how_many}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Move one cohort's post-admission conversations off the admissions they recap."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in settled(patient, emr.get(mrn) or [],
                                      seeds.get(mrn) or {}).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted.get("a chat moved to after the admission it recaps") and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every chat about an admission come after the patient came home from it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
