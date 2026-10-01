"""
Takes the septic column of the old template off the admissions that were never septic.

The admission screen was drawn from a two-column template -- one normal, one septic-looking -- chosen
on the severity flag, and `vary_admission_screens` replaced the screen with each patient's own blood.
The full blood count beside it was drawn from the same template and was not replaced, so sixty
admissions still open with the septic column's pair: a haemoglobin of 9.4 g/dL and a white cell count
of 16.8 x10^9/L, the same two numbers in sixty different people. Either number alone is one a patient
can have. Together, to one decimal place, in that many records, they are a template.

The admission day's pair is redrawn from the band that patient's own age and sex put them in, moved in
the direction a systemic illness moves it where the admission really is one. The days that follow are
shifted by the same amount, so a haemoglobin recovering 9.4 to 10.2 to 10.8 still recovers by the same
steps from wherever that patient started. Nothing else in the count moves.

Usage:
    python src/sampling/vary_shared_admission_bloods.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from data.screening_bloods import (
    ADMISSION_DAY,
    SYSTEMICALLY_UNWELL,
    band_for,
    screen_for,
    _screen_parameter_for,
    _what_it_is_about,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The columns the old template left behind, and how close a reading has to be to count as one of
# them. A set is a template only when every value in it appears together on one admission day: any one
# of them alone is a number a patient can have. The second set surfaced once the screen began taking
# its electrolytes from the panel beside it rather than drawing its own.
TEMPLATES: Tuple[Dict[str, float], ...] = (
    {"Haemoglobin": 9.4, "White cell count": 16.8},
    {"Sodium": 131.0, "Potassium": 3.2, "Creatinine": 162.0, "Random blood glucose": 3.1},
)
SAME_READING = 0.05
# How a count recovers over an admission, which is what the later days of the panel record. A
# haemoglobin climbs by grams a day, so the days that follow keep their distance from the first. A
# leucocytosis settles by a fraction of itself, so they keep their ratio to it. Shifting a white cell
# count by the same amount as its first day turned a resolving leucocytosis into a neutropenia.
MOVES_BY_THE_SAME_AMOUNT = ("Haemoglobin",)
# Where the illness was never systemic there was no abnormality to recover from, so the count sits
# inside the patient's own band throughout. Where it was, the count is allowed the range an unwell
# ward patient really shows.
WHEN_UNWELL_RANGE = {"Haemoglobin": (4.0, 18.0), "White cell count": (1.0, 30.0),
                     "Sodium": (118.0, 150.0), "Potassium": (2.5, 6.5),
                     "Creatinine": (50.0, 900.0), "Random blood glucose": (2.0, 25.0)}
LEADING_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)")


def _value_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result opens with, or `None` when it records no number."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return float(found.group(1)) if found else None


def _restated(metric: Dict[str, Any], value: float, places: int) -> Dict[str, Any]:
    """The same result carrying a different number, with the unit it was written in."""
    unit = LEADING_NUMBER.sub("", str(metric.get("observed_value") or ""), count=1).strip()
    written = f"{round(value, places):g}" if places else f"{round(value):g}"
    return {**metric, "observed_value": f"{written} {unit}".strip()}


def _places_in(metric: Dict[str, Any]) -> int:
    """How many decimals the result was written to, so the redrawn one reads the same way."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    written = found.group(1) if found else ""
    return len(written.partition(".")[2])


def results_for(event: Dict[str, Any], parameter: str) -> List[Tuple[int, Dict[str, Any], int]]:
    """Every reading of one analyte in a visit's panels, with where it sits.

    Args:
        event: The visit.
        parameter: The screen's name for the analyte.

    Returns:
        (the panel's position, the result, the result's position) for each reading.
    """
    found = []
    for place, panel in enumerate(event.get("lab_results") or []):
        for position, metric in enumerate(panel.get("metrics") or []):
            if _screen_parameter_for(str(metric.get("name") or "")) == parameter:
                found.append((place, metric, position))
    return found


def _reports_on_the_day(event: Dict[str, Any], parameter: str, reading: float) -> bool:
    """Whether the admission day reports one analyte at one reading."""
    for place, metric, _ in results_for(event, parameter):
        if event["lab_results"][place].get("day") not in (None, ADMISSION_DAY):
            continue
        value = _value_of(metric)
        if value is not None and abs(value - reading) < SAME_READING:
            return True
    return False


def templates_carried_by(event: Dict[str, Any]) -> List[Dict[str, float]]:
    """Every one of the old template's columns this visit's admission day opens with.

    Args:
        event: The visit.

    Returns:
        The columns, each one entirely reported on the admission day.
    """
    return [column for column in TEMPLATES
            if all(_reports_on_the_day(event, parameter, reading)
                   for parameter, reading in column.items())]


def _drawn_afresh(patient: Dict[str, Any], event: Dict[str, Any], parameter: str) -> Optional[float]:
    """What this patient's own blood would show for one analyte at this visit."""
    without_its_panels = {**event, "lab_results": []}
    for metric in screen_for(patient, without_its_panels)["metrics"]:
        if metric.get("name") == parameter:
            return _value_of(metric)
    return None


def _allowed(patient: Dict[str, Any], event: Dict[str, Any], parameter: str) -> Tuple[float, float]:
    """The range this analyte may take at this visit, given what the admission is for."""
    if SYSTEMICALLY_UNWELL.search(_what_it_is_about(event)):
        return WHEN_UNWELL_RANGE.get(parameter, (0.1, 1000.0))
    return band_for(parameter, float(patient.get("age") or 40.0), patient.get("sex"))


def _carried_over(was: float, first: float, afresh: float, parameter: str) -> float:
    """What a later day reads once the first day has moved, keeping how the count was recovering."""
    if parameter in MOVES_BY_THE_SAME_AMOUNT:
        return afresh + (was - first)
    return afresh * (was / first) if first else afresh


def redraw(patient: Dict[str, Any], event: Dict[str, Any]) -> int:
    """Redraw one visit's templated pair as this patient's own, in place.

    Args:
        patient: The patient, read for their age and sex.
        event: The visit, corrected in place.

    Returns:
        How many readings moved.
    """
    moved = 0
    for parameter, reading in {name: reading for column in templates_carried_by(event)
                               for name, reading in column.items()}.items():
        afresh = _drawn_afresh(patient, event, parameter)
        if afresh is None:
            continue
        low, high = _allowed(patient, event, parameter)
        for place, metric, position in results_for(event, parameter):
            was = _value_of(metric)
            if was is None:
                continue
            carried = _carried_over(was, reading, afresh, parameter)
            panel = event["lab_results"][place]
            panel["metrics"][position] = _restated(metric, min(high, max(low, carried)),
                                                   _places_in(metric))
            moved += 1
    return moved


def redraw_cohort(cohort: str, dry_run: bool) -> Counter:
    """Redraw every templated admission pair in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counter of what was redrawn.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        for event in emr.get(patient["mrn_no"]) or []:
            if not templates_carried_by(event):
                continue
            if redraw(patient, event):
                tally["an admission opening with the old template's septic pair"] += 1
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Takes the septic column of the old template off the admissions that were never septic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = redraw_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} admissions redrawn")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
