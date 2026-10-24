"""
Gives each of a patient's visits a day no other visit of theirs shares.

Eight hundred and seventy-seven days across four hundred and fifty-five patients carry two visits,
and eight carry three: 1,762 encounters in all. None of it was dated that way on purpose. The
offsets are written in round units -- "-8 months" on a hundred and seventy-four of these, "-4
months" on a hundred and sixty-eight -- and `parse_date_offset_days_ago` reads a month as thirty
days, so two visits a few days apart land on the same day and every pass that compares days reads
them as simultaneous. A chat citing one of them cannot be told which it means; a visit's own
arrival readings cannot be told from its neighbour's.

The record already spells a precise date in days: eight hundred offsets are written that way
beyond the two-month mark, "-245 days", "-420 days", "-630 days". So a visit that has to move is
written in days, and one that does not keeps the spelling it has.

One arrival that moves to a more intensive bed the same day is exempt: ten pairs are a ward
escalating to intensive care, which `let_no_two_stays_hold_the_same_night` reads as a transfer
rather than two stays, and pulling those apart would make a readmission out of it. Sixty emergency
attendances followed by an admission are not exempt -- none of their notes says the patient came
from the department next door, and each reads as its own visit.

One more stays where it is: an overnight stay whose day back is a night another admission was
already holding. PT000105 shares a day between a ward arrival and a clinic appointment, and the
ward arrival cannot move without landing inside the stay five days before it, so that pair keeps
its date. An overlapping admission is a worse record than a shared one.

Which one moves follows from what else reads these dates. A conversation that looks back at a
visit has to fall after it, so a visit may be moved further into the past and never nearer to
today: the visits are walked from the most recent backwards, and each one that is not already
older than the one after it is pushed back a day at a time until it is. The most recent visit of
every group keeps its date, the shift is one day in all but a handful, and no visit ever crosses
another.

The planned timeline carries the same offset under `planned_date_offset`, and the two agree on
every one of the eleven thousand encounters in the corpus, so both move together.

Usage:
    python src/sampling/let_each_visit_have_a_day_of_its_own.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_no_two_stays_hold_the_same_night import A_BED, A_DAY_AFTER_DISCHARGE, _nights

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The least a visit can be moved to stop sharing a day.
A_DAY = 1.0
# One arrival that moves to a more intensive bed the same day is a transfer, not two visits, and
# `let_no_two_stays_hold_the_same_night` reads the pair that way: the second stay continuing the
# first rather than overlapping it. Ten pairs are a ward escalating to intensive care like that,
# and pulling them a day apart turns a transfer into a readmission the night after discharge.
# An emergency attendance followed by an admission is not here: sixty of those share a day, none
# of their notes says the patient came from the department next door, and each reads as its own
# visit.
# A month is thirty days and a year three hundred and sixty-five, so a round offset can read as a
# half day; adding to one in floating point can read as a ten-thousandth of one, and nobody writes
# that down.
AS_FINE_AS_A_DATE_GETS = 1


def as_the_record_spells_it(day: float) -> str:
    """One date as the record writes a precise one.

    Args:
        day: How many days before today the visit is.

    Returns:
        The offset, in the days spelling eight hundred of the corpus's own offsets use.
    """
    return f"-{day:g} days"


def it_is_one_arrival(earlier: str, later: str) -> bool:
    """Whether a visit and the one after it on the same day are one arrival moving bed.

    Args:
        earlier: The setting of the earlier-numbered visit.
        later: The setting of the one after it.

    Returns:
        Whether the second continues the first in a more intensive bed.
    """
    return earlier in A_BED and later in A_BED and A_BED.index(later) > A_BED.index(earlier)


def the_room_a_stay_leaves(stays: List[Tuple[float, float]], day: float) -> bool:
    """Whether an overnight stay beginning on this day would fit between the others.

    Args:
        stays: Each other stay as (the day it began, the night it ran to).
        day: The day the stay would begin.

    Returns:
        Whether it clears every one of them, discharge day and the day after it included, which is
        the room `let_no_two_stays_hold_the_same_night` asks for.
    """
    return all(day > began or day <= ran_to - A_DAY_AFTER_DISCHARGE for began, ran_to in stays)


def the_days_pulled_apart(dated: List[Tuple[int, float, str]],
                          stays: Optional[Dict[int, float]] = None) -> Dict[int, float]:
    """One patient's visit days, with no two of them equal that should not be.

    Args:
        dated: Each visit as (event index, days before today, care setting), in any order.
        stays: How many nights each overnight visit ran, by event index, so that one is never
            pushed back into the nights another was already holding.

    Returns:
        The day each visit should carry, by event index. A visit is only ever moved further into
        the past, so that every conversation looking back at one still falls after it, and a
        transfer to a more intensive bed keeps the day of the arrival it continues. A stay that
        cannot be moved without landing inside another keeps the day it shares, because an
        overlapping admission is a worse record than a shared date.
    """
    stays = stays or {}
    beds = [(day, day - stays[index]) for index, day, _ in dated if index in stays]
    wanted: Dict[int, float] = {}
    oldest_so_far: Optional[Tuple[float, str]] = None
    for index, day, setting in sorted(dated, reverse=True):
        if oldest_so_far is not None and day <= oldest_so_far[0]:
            if not (day == oldest_so_far[0] and it_is_one_arrival(setting, oldest_so_far[1])):
                moved = round(oldest_so_far[0] + A_DAY, AS_FINE_AS_A_DATE_GETS)
                others = [one for one in beds if one[0] != day]
                if index not in stays or the_room_a_stay_leaves(others, moved):
                    day = moved
        wanted[index] = day
        oldest_so_far = (day, setting)
    return wanted


def the_visits_dated(patient: Dict[str, Any], encounters: Any) -> int:
    """Give one patient's visits days of their own, in place.

    Args:
        patient: The patient, whose planned timeline is corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits were moved.
    """
    dated = [(e["metadata"]["event_index"], days_ago(str(e["metadata"].get("date_offset") or "")),
              str(e["metadata"].get("setting") or "")) for e in encounters or ()]
    dated = [row for row in dated if row[1] is not None]
    if len(dated) < 2:
        return 0
    stays = {e["metadata"]["event_index"]: _nights(e) for e in encounters or ()
             if e["metadata"].get("setting") in A_BED}
    wanted = the_days_pulled_apart(dated, stays)
    moved = 0
    for encounter in encounters or ():
        metadata = encounter["metadata"]
        index = metadata["event_index"]
        if index not in wanted or days_ago(str(metadata.get("date_offset") or "")) == wanted[index]:
            continue
        metadata["date_offset"] = as_the_record_spells_it(wanted[index])
        moved += 1
    for entry in patient.get("expected_event_timeline") or ():
        index = entry.get("event_index")
        if index in wanted and days_ago(str(entry.get("planned_date_offset") or "")) != wanted[index]:
            entry["planned_date_offset"] = as_the_record_spells_it(wanted[index])
    return moved


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's visits days of their own."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    moved = sum(the_visits_dated(patient, emr.get(patient["mrn_no"])) for patient in patients)
    if moved and not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return {"a visit given a day of its own": moved} if moved else {}


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
