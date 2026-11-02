"""Let a visit sit where its own episode puts it.

An emergency attendance that ends "admit to the inpatient ward" and a ward stay that opens on the
same pressure, the same complaint and the same first day are one episode, and the corpus dates such
a pair a day apart: PT000031's hyperosmolar state is an emergency at minus 961 days and a ward stay
at minus 960.

Two pairs are dated otherwise.

PT000031's hypertensive emergency is an emergency attendance at minus 365 days whose plan reads
"09:30 - Admit to inpatient ward for continued IV BP control", and the ward stay that follows it,
opening on a pressure of 210/124 against the emergency's 210/128, is dated minus 361 -- four days
later, with nothing in between.

PT000210's two coronary visits look like such a pair and are not. The ward stay is at minus 511
days and the emergency attendance at minus 480, and both load aspirin 300 mg and clopidogrel
300 mg; but a man with known ischaemic heart disease who presents again at rest a month later is
re-loaded, each note carries its own presentation, and re-dating either one puts the chart's index
order and its day order at odds. What the later attendance owes the record is the admission a
month before it, which its history does not mention; that belongs to the pass that keeps a note to
what its record holds.

EV000309's two postpartum visits are dated correctly and hold each other's consultation. The
earlier one, at minus fourteen days, reads "returns for review 1 week after the initial visit",
reports a repeat Edinburgh score of 14 and a haemoglobin that "persists", and assesses a "partial
response to sertraline after 1 week". The later one, four days after it, reports three weeks of
symptoms since delivery, a first Edinburgh score of 16, the first full blood count and thyroid
panel, and assesses "moderate postpartum depression" -- an initial consultation, filed second. Each
visit's recorded severity matches the other's prose, so moving the two consultations, with their
panels and their observations, settles the severities too.

Usage:
    python src/sampling/let_a_visit_sit_where_its_episode_puts_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}
PATIENT_FILES: Dict[str, str] = {"main": "patients.json", "eval": "patient_eval.json"}

# What a consultation holds, as against the metadata that files it.
WHAT_A_CONSULTATION_HOLDS: Tuple[str, ...] = ("note", "vitals", "lab_results", "imaging_results")


class AsTheDayIsDated(NamedTuple):
    """One visit dated away from the episode that sent it."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_DAY_IS_DATED: Tuple[AsTheDayIsDated, ...] = (
    AsTheDayIsDated("main", "PT000031", 19, "-361 days", "-364 days"),
)


class WhoseConsultationsAreCrossed(NamedTuple):
    """Two visits of one record holding each other's consultation."""

    cohort: str
    mrn: str
    earlier: int
    later: int


WHOSE_CONSULTATIONS_ARE_CROSSED: Tuple[WhoseConsultationsAreCrossed, ...] = (
    WhoseConsultationsAreCrossed("eval", "EV000309", 1, 2),
)


class AsTheReviewIsSpaced(NamedTuple):
    """One interval a moved consultation has to count from its new day."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_REVIEW_IS_SPACED: Tuple[AsTheReviewIsSpaced, ...] = (
    AsTheReviewIsSpaced(
        "eval", "EV000309", 1, "plan",
        "A review is planned in one week", "A review is planned in a few days"),
    AsTheReviewIsSpaced(
        "eval", "EV000309", 2, "subjective",
        "returns for review 1 week after the initial visit",
        "returns for review four days after the initial visit"),
    AsTheReviewIsSpaced(
        "eval", "EV000309", 2, "assessment",
        "partial response to sertraline after 1\u202fweek",
        "partial response to sertraline after four days"),
)


def the_day_settled(encounters: Sequence[Dict[str, Any]], row: AsTheDayIsDated) -> int:
    """Let one visit be dated where the episode that sent it puts it.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the offset as it reads.

    Returns:
        1 if the offset moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit is not there, or carries neither offset.
    """
    for encounter in encounters:
        metadata = encounter["metadata"]
        if metadata["event_index"] != row.at:
            continue
        if metadata["date_offset"] == row.instead:
            return 0
        if metadata["date_offset"] != row.was:
            msg = f"{row.mrn} visit {row.at} is dated {metadata['date_offset']}, not {row.was}"
            raise ValueError(msg)
        metadata["date_offset"] = row.instead
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_plan_settled(patient: Dict[str, Any], row: AsTheDayIsDated) -> int:
    """Let the planned timeline carry the day the chart now gives that visit.

    Args:
        patient: The patient record, edited in place.
        row: The visit and the offset as it reads.

    Returns:
        1 if the planned offset moved, 0 if it was already settled.
    """
    for planned in patient.get("expected_event_timeline") or []:
        if planned.get("event_index") != row.at:
            continue
        if planned.get("planned_date_offset") == row.instead:
            return 0
        planned["planned_date_offset"] = row.instead
        return 1
    return 0


def the_consultations_uncrossed(encounters: Sequence[Dict[str, Any]],
                               row: WhoseConsultationsAreCrossed) -> int:
    """Let each of two crossed visits hold the consultation that is its own.

    The metadata stays where it is -- the days, the settings and the recorded severities are right
    -- and the note, the observations and the panels move between them.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The record and the two visits that hold each other's consultation.

    Returns:
        1 if the consultations moved, 0 if they were already settled.

    Raises:
        ValueError: If either visit is not there.
    """
    found: Dict[int, Dict[str, Any]] = {}
    for encounter in encounters:
        at = encounter["metadata"]["event_index"]
        if at in (row.earlier, row.later):
            found[at] = encounter
    if len(found) != 2:
        msg = f"{row.mrn} has no visits {row.earlier} and {row.later} to uncross"
        raise ValueError(msg)
    earlier, later = found[row.earlier], found[row.later]
    opening = (earlier.get("note") or {}).get("note") or {}
    if "returns for review" not in str(opening.get("subjective", "")):
        return 0
    for held in WHAT_A_CONSULTATION_HOLDS:
        earlier[held], later[held] = later.get(held), earlier.get(held)
    return 1


def the_plan_uncrossed(patient: Dict[str, Any], row: WhoseConsultationsAreCrossed) -> int:
    """Let the planned timeline's two summaries follow the consultations that moved.

    Args:
        patient: The patient record, edited in place.
        row: The record and the two visits whose consultations moved.

    Returns:
        1 if the summaries moved, 0 if there were none to move.
    """
    planned: List[Dict[str, Any]] = patient.get("expected_event_timeline") or []
    held = {entry.get("event_index"): entry for entry in planned}
    earlier, later = held.get(row.earlier), held.get(row.later)
    if not earlier or not later:
        return 0
    for field in ("encounter_summary", "key_highlights"):
        earlier[field], later[field] = later.get(field), earlier.get(field)
    return 1


def the_review_settled(encounters: Sequence[Dict[str, Any]], row: AsTheReviewIsSpaced) -> int:
    """Let one interval count from the day its consultation now sits on.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the interval as it reads.

    Returns:
        1 if the interval moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the interval is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every visit in one cohort sit where its own episode puts it.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    patient_path = DATA_DIR / PATIENT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    patients = json.loads(patient_path.read_text())
    held = {patient["mrn_no"]: patient for patient in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_DAY_IS_DATED:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        moved = the_day_settled(emr[row.mrn], row)
        tally("a visit dated away from the episode that sent it", moved)
        if row.mrn in held:
            the_plan_settled(held[row.mrn], row)
    for row in WHOSE_CONSULTATIONS_ARE_CROSSED:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        moved = the_consultations_uncrossed(emr[row.mrn], row)
        tally("two visits holding each other's consultation", moved)
        if moved and row.mrn in held:
            the_plan_uncrossed(held[row.mrn], row)
    for row in AS_THE_REVIEW_IS_SPACED:
        if row.cohort == cohort and row.mrn in emr:
            tally("an interval counted from the day the consultation now sits on",
                  the_review_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
        write(patient_path, patients)
    return counted


def main() -> None:
    """Let a visit sit where its own episode puts it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
