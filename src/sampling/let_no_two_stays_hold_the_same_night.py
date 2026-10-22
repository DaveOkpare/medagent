"""Stop two admissions claiming the same night.

Thirty-seven records put a patient in two beds at once. The commonest signature is a date written in
two units: an admission at "-2 months" that runs five nights and the next at "-8 weeks", which is
four days later, so the second arrival falls on the fourth night of the first stay. The rest are two
ward admissions dated the same day for two different illnesses, each claiming its own five nights.

An escalation from a ward to intensive care on the same day is not one of these. That is one
admission getting worse, which is how the corpus records a transfer, so a pair whose second record
is the more intensive setting is left alone.

The later arrival moves to the day after the earlier discharge. Nothing is shortened: a stay's
length is written out again in its observation chart and in "Day 3" narration, and trimming the
field alone would contradict both. Moving one stay can push it onto the next, so the record is swept
until it settles.

Two records hold three stays inside a fortnight, which no amount of moving fits. The stay nothing
cites is dropped there, and a pair that is all cited is reported rather than forced.

Usage:
    python src/sampling/let_no_two_stays_hold_the_same_night.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The settings a patient is kept in overnight, from the least intensive up. A later record in a more
# intensive setting on the same day is the same admission escalating, not a second one.
A_BED = ("Inpatient Ward", "ICU / Intensive Care")
AS_A_DATE_IS_WRITTEN = "-{days:.0f} days"
# A stay with no recorded length still held the patient for a night.
A_STAY_IS_AT_LEAST = 1
# The gap left between a discharge and the next arrival.
A_DAY_AFTER_DISCHARGE = 1


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str(encounter["metadata"].get("date_offset") or "")) or 0.0)


def _nights(encounter: Dict[str, Any]) -> float:
    """How many nights a stay held the patient."""
    return encounter.get("length_of_stay_days") or A_STAY_IS_AT_LEAST


def it_is_the_same_admission_escalating(earlier: Dict[str, Any], later: Dict[str, Any]) -> bool:
    """Whether the second record continues the first in a more intensive bed on the same day.

    Args:
        earlier: The stay already running.
        later: The stay that begins while it does.

    Returns:
        `True` where this is a transfer rather than a second admission.
    """
    if _when(earlier) != _when(later):
        return False
    settings = [encounter["metadata"].get("setting") for encounter in (earlier, later)]
    return A_BED.index(settings[1]) > A_BED.index(settings[0])


def the_stays_in(encounters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every overnight stay in one record, oldest first.

    Args:
        encounters: The patient's visits.

    Returns:
        The stays, in the order the patient had them.
    """
    return sorted((encounter for encounter in encounters
                   if encounter["metadata"].get("setting") in A_BED), key=lambda one: -_when(one))


def the_room_before(encounters: Sequence[Dict[str, Any]], moving: Dict[str, Any]) -> float:
    """The fewest days ago a visit may be dated without passing the visit after it.

    Args:
        encounters: The patient's visits.
        moving: The visit being moved.

    Returns:
        The day, exclusive, that the move must stay behind.
    """
    arrival = _when(moving)
    later = [_when(encounter) for encounter in encounters
             if encounter is not moving and _when(encounter) < arrival]
    return max(later) if later else 0.0


def the_cited_visits(record: Dict[str, Any]) -> FrozenSet[int]:
    """Every visit a patient's conversations read.

    Args:
        record: Their conversations.

    Returns:
        The event indices cited.
    """
    return frozenset(index for session in record.get("sessions") or ()
                     for segment in session.get("segments") or ()
                     for index in segment.get("linked_emr_event_indices") or ())


def _one_sweep(encounters: List[Dict[str, Any]], patient: Dict[str, Any],
               cited: FrozenSet[int]) -> Tuple[int, int, List[str]]:
    """Separate or drop the first overlapping pair found, in place."""
    planned = {entry.get("event_index"): entry
               for entry in patient.get("expected_event_timeline") or ()}
    crowded: List[str] = []
    stays = the_stays_in(encounters)
    for position, later in enumerate(stays[1:], start=1):
        earlier = stays[position - 1]
        if _when(later) <= _when(earlier) - _nights(earlier):
            continue
        if it_is_the_same_admission_escalating(earlier, later):
            continue
        wanted = _when(earlier) - _nights(earlier) - A_DAY_AFTER_DISCHARGE
        if wanted <= the_room_before(encounters, later):
            # Nothing can be moved into the gap, so one of the pair goes. The later stay is tried
            # first, and the earlier one where a conversation reads the later.
            spare = next((stay for stay in (later, earlier)
                          if stay["metadata"]["event_index"] not in cited), None)
            if spare is None:
                crowded.append(f"E{earlier['metadata']['event_index']}"
                               f" and E{later['metadata']['event_index']}")
                continue
            index = spare["metadata"]["event_index"]
            encounters.remove(spare)
            patient["expected_event_timeline"] = [
                entry for entry in patient.get("expected_event_timeline") or ()
                if entry.get("event_index") != index]
            patient["expected_num_encounters"] = len(encounters)
            return 0, 1, crowded
        written = AS_A_DATE_IS_WRITTEN.format(days=wanted)
        later["metadata"]["date_offset"] = written
        entry = planned.get(later["metadata"]["event_index"])
        if entry is not None:
            entry["planned_date_offset"] = written
        return 1, 0, crowded
    return 0, 0, crowded


def the_overlaps_separated(encounters: List[Dict[str, Any]], patient: Dict[str, Any],
                           record: Dict[str, Any]) -> Tuple[int, int, List[str]]:
    """Move or drop every stay that begins during the one before it, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        patient: Their biodata, whose planned timeline follows the move.
        record: Their conversations, read for which visits are cited.

    Returns:
        How many stays moved, how many were dropped, and the pairs that stayed as they are.
    """
    cited = the_cited_visits(record)
    moved = dropped = 0
    crowded: List[str] = []
    while True:
        took, cut, crowded = _one_sweep(encounters, patient, cited)
        moved += took
        dropped += cut
        if not took and not cut:
            return moved, dropped, crowded


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Separate one cohort's overlapping stays."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    moved = dropped = 0
    crowded: Dict[str, List[str]] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        emr.setdefault(mrn, [])
        took, cut, tight = the_overlaps_separated(emr[mrn], patient, seeds.get(mrn) or {})
        moved += took
        dropped += cut
        if tight:
            crowded[mrn] = tight
    if (moved or dropped) and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    counted: Dict[str, Any] = {}
    if moved:
        counted["a stay moved off the night another one held"] = moved
    if dropped:
        counted["a stay the record cannot fit, dropped where nothing cites it"] = dropped
    if crowded:
        counted["a pair with no room and nothing to drop"] = crowded
    return counted


def main() -> None:
    """Let no two stays hold the same night."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
