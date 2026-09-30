"""
Puts a recorded weight back on the line the patient's own record draws.

Every visit written for a gap in the record was written from a plan that knew nothing about what the
patient weighed at the visits either side of it, so each took the weight from their biodata -- their
weight today -- and dropped it into a month two years ago. A toddler reads 11.3 kg between two visits
a month apart that weighed him at 7.5 and 7.9; a woman reads 108 kg between two that weighed her at
88 and 95.

The weight is the part that is wrong, and the record itself says what it should have been: the visits
before and after were real measurements, and the day in between falls on the line between them. What
counts as too far off that line depends on who it is -- a child grows, an adult does not gain ten
kilos in a fortnight -- and the figure is restated wherever the note quotes it, so the observation and
the prose agree.

Usage:
    python src/sampling/settle_recorded_weights.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks
from data.corpus_files import write
from sampling.body_weight_coherence import RecordedWeight, size_on

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The observation line's own weight: the word, then the figure it records. Only a figure this sentence
# introduces is restated, so "he has lost 4 kg since he weighed 52 kg" keeps both of its numbers.
WEIGHT_RECORDED = re.compile(r"(weight[^.\n]{0,16}?)(\d+(?:\.\d+)?)(\s*kg\b)", re.I)
PLACES = 1
DAYS_PER_MONTH = 30.44
# Up to what age the growth curve, rather than a monthly allowance, says what a weight may do.
CHILD_MAX_AGE = 16.0
# What a child's weight may sit off the line between two measurements, where those two are close
# together: a growing child is never exactly on it.
CHILD_ROOM_KG = 1.5
# What an adult's weight may do in a month, and the room a single reading gets on top of that. Real
# weight change is slow; a figure further off than this came from somewhere other than the scales.
ADULT_KG_PER_MONTH = 2.0
ADULT_ROOM_KG = 3.0
# How close a recorded weight has to be to the biodata figure to be that figure copied in.
SAME_WEIGHT_KG = 0.05


def settle_weights(patient: Dict[str, Any], events: List[Dict[str, Any]], tally: Counter) -> int:
    """Bring every weight that swings off one patient's own trend back onto it.

    Args:
        patient: The patient, read for the weight their biodata records today.
        events: The patient's encounters, corrected in place.
        tally: Counter of what was settled, updated in place.

    Returns:
        How many weights were restated.
    """
    record = checks.build_record(patient, events, {})
    today = patient.get("weight_kg")
    changed = 0
    for index, weight in _weights_off_the_curve(record, patient).items():
        event = next((item for item in events if item["metadata"]["event_index"] == index), None)
        if event is None:
            continue
        recorded = (event.get("vitals") or {}).get("weight_kg")
        event.setdefault("vitals", {})["weight_kg"] = weight
        _restate_in_note(event, recorded, weight)
        tally[f"a weight of {recorded} kg where the record draws {weight} kg"] += 1
        changed += 1
    return changed


def _weights_off_the_curve(record: checks.PatientRecord, patient: Dict[str, Any]) -> Dict[int, float]:
    """The visits whose weight the record's own neighbouring measurements contradict.

    Args:
        record: The patient as the viewer reads them.
        patient: The patient, read for the weight their biodata records, which an inserted visit
            copied, and for the growth a child's own centile implies.

    Returns:
        Event index to the weight the neighbouring visits put on that day.
    """
    weighed = sorted((visit for visit in record.encounters if visit.weight_kg),
                     key=lambda visit: visit.days)
    # A visit whose weight is not the biodata figure was weighed on the day, so it is an anchor and
    # never moves. Only the copies are settled, and settling them against fixed anchors converges in
    # one pass instead of each correction moving the line for the next.
    measured = [visit for visit in weighed
                if not _is_the_biodata_weight(visit, patient.get("weight_kg"))]
    wanted: Dict[int, float] = {}
    # `body_weight_coherence` records a weight as (days ago, kilograms).
    anchors = tuple((abs(visit.days), visit.weight_kg) for visit in measured)
    for visit in weighed:
        if visit in measured:
            continue
        before, after = _anchors_around(visit, measured)
        expected = (_between(before, after, visit.days) if before and after
                    else _from_one_side(patient, visit, anchors))
        if expected is None:
            continue
        if abs(visit.weight_kg - expected) > _allowed_swing(visit, before, after, anchors):
            wanted[visit.index] = round(expected, PLACES)
    return wanted


def _from_one_side(patient: Dict[str, Any], visit: checks.Encounter,
                   anchors: Tuple[RecordedWeight, ...]) -> Optional[float]:
    """The weight a visit with a measurement on only one side of it should carry.

    There is no line to fall on, so the nearest real measurement answers: an adult weighs about what
    they weighed at it, and a child is carried along their own growth centile, which is what
    `body_weight_coherence` already works out for a visit being built.

    Args:
        patient: The patient's biodata entry.
        visit: The visit whose weight is in question.
        anchors: The weights measured on the day at this patient's other visits.

    Returns:
        The weight, or `None` when the record holds no measurement to go on.
    """
    if not anchors:
        return None
    weight, _ = size_on(patient, abs(visit.days), anchors)
    return weight


def _is_the_biodata_weight(visit: checks.Encounter, today: Optional[float]) -> bool:
    """Whether this visit records the patient's weight today rather than their weight that day."""
    return bool(today and visit.weight_kg and abs(visit.weight_kg - today) < SAME_WEIGHT_KG)


def _anchors_around(visit: checks.Encounter,
                    measured: List[checks.Encounter]) -> Tuple[Optional[checks.Encounter],
                                                               Optional[checks.Encounter]]:
    """The nearest weighed visits either side of this one."""
    before = [other for other in measured if other.days < visit.days]
    after = [other for other in measured if other.days > visit.days]
    return (max(before, key=lambda other: other.days) if before else None,
            min(after, key=lambda other: other.days) if after else None)


def _allowed_swing(visit: checks.Encounter, before: Optional[checks.Encounter],
                   after: Optional[checks.Encounter], anchors: Tuple) -> float:
    """How far a weight may sit off the line between its neighbours before it is the wrong weight.

    A child grows, so their line has a slope of its own and the room around it is the room the growth
    curve leaves. An adult's weight moves slowly, and what it may do over the interval is what decides
    whether the figure belongs to that day or was copied in from another one.

    Where there is a measurement on only one side, the interval is the gap to that one.

    Args:
        visit: The visit whose weight is in question.
        before: The measurement before it, where there is one.
        after: The measurement after it, where there is one.
        anchors: Every weight measured on the day, for the one-sided case.

    Returns:
        The distance in kilograms that is still that patient's own weight.
    """
    nearest = min((abs(days - abs(visit.days)) for days, _ in anchors), default=0.0)
    span = abs(after.days - before.days) if before and after else nearest
    months = max(span / DAYS_PER_MONTH, 0.5)
    if visit.age < CHILD_MAX_AGE:
        drift = abs(before.weight_kg - after.weight_kg) if before and after else CHILD_ROOM_KG
        return max(drift, CHILD_ROOM_KG)
    return ADULT_KG_PER_MONTH * months + ADULT_ROOM_KG


def _between(before: checks.Encounter, after: checks.Encounter, days: float) -> Optional[float]:
    """The weight the two measurements either side put on a day between them."""
    span = after.days - before.days
    if span <= 0:
        return None
    return before.weight_kg + (after.weight_kg - before.weight_kg) * (days - before.days) / span


def _restate_in_note(event: Dict[str, Any], recorded: Any, weight: float) -> None:
    """Rewrite the figure the note gives this weight, so the prose and the observation agree.

    Only the figure the observation line itself records is restated, and only where it matches the
    weight being replaced, so a sentence about how much the child has lost keeps its own numbers.

    Args:
        event: The encounter whose note is corrected in place.
        recorded: The weight as it was written.
        weight: The weight as it now reads.
    """
    if recorded is None:
        return
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if isinstance(written, str):
            note[field] = WEIGHT_RECORDED.sub(
                lambda found: f"{found.group(1)}{_figure(weight)}{found.group(3)}"
                if abs(float(found.group(2)) - float(recorded)) < 0.05 else found.group(0), written)


def _figure(weight: Any) -> str:
    """A weight written the way a note writes it, without a trailing zero."""
    return f"{float(weight):g}"


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Bring every child's weight in one cohort back onto their own curve.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was settled.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        settle_weights(patient, events, tally)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Puts the children's weights back on the lines their records draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} weights settled")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
