"""
Makes every encounter record the height and weight the patient actually had that day.

An adult does not grow, and a child grows along a curve, but encounters written before the
corpus had one rule for body size recorded whatever height the generation happened to
produce -- so a 40-year-old's chart can show 176 cm at one visit and 183 cm at the next.
Height is settled by `sampling/body_weight_coherence.size_on`.

Weight is a real observation, so it is left alone except where the series itself cannot be
true. Two things in it cannot: a single reading far from everything else the patient has ever
weighed -- 85 kg at twenty visits and 51.7 kg at one, which is two generation runs disagreeing
rather than a patient -- and a change between two visits weeks apart that no body makes. The
first is snapped back toward the patient's own median, the second is limited to a rate a
person can actually gain or lose. A child is held to their own growth centile instead, since
for them changing weight is the normal case.

Whatever the numbers end up as, the note has to agree with them: every stated weight, height
and BMI in the prose is rewritten to match, because a record an assistant reads back cannot
say one thing in the vitals and another in the sentence below.

Usage:
    python src/sampling/reconcile_encounter_size.py [--dry-run]
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.body_weight_coherence import body_mass_index, median_size, recorded_weights, size_on
from schema.EMR import EMRTimelineEvent

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORTS: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)
# Heights within this of the expected value are the same measurement, rounded differently.
HEIGHT_TOLERANCE_CM = 1.0
WEIGHT_TOLERANCE_KG = 0.05
ADULT_AGE = 18.0
DAYS_PER_YEAR = 365.25
# A single reading this far from everything else the patient has weighed is a slip, not a
# patient: it comes from a second generation run writing its own constant into the same chart.
OUTLIER_KG = 20.0
# How far a child may sit off their own growth centile before the reading is the thing at fault.
# Kept tight, because the bound that matters is between consecutive weighings: at a quarter either
# way, one visit could sit at -25% and the next at +25%, and the child would appear to have gained
# half their body weight between two clinic appointments while each reading looked defensible.
# Seven per cent either way keeps consecutive weighings inside the fifteen per cent a real child
# can move between two visits four months apart.
CHILD_TOLERANCE = 0.07
# The most weight a body gains or loses between two visits this close together.
JUMP_WINDOW_DAYS = 91.0
MAX_JUMP_KG = 9.0
MIN_JUMP_KG = 3.0
JUMP_PASSES = 6

_STATED_BMI = re.compile(r"\bBMI\s+(\d{1,2}(?:\.\d)?)", re.I)
_STATED_WEIGHT = re.compile(r"\b[Ww]eight\s+(\d{1,3}(?:\.\d)?)\s*kg")
_STATED_HEIGHT = re.compile(r"\b[Hh]eight\s+(\d{2,3}(?:\.\d)?)\s*cm")


def _note_fields(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    body = (event.get("note") or {}).get("note")
    if isinstance(body, dict):
        for field, text in body.items():
            if isinstance(text, str) and text:
                yield field, text


def restate_measurements(event: Dict[str, Any], weight_kg: Optional[float], height_cm: Optional[float]) -> int:
    """Rewrite the weight, height and BMI the note states so they match the corrected vitals.

    Args:
        event: The EMR event, whose note is updated in place.
        weight_kg: The encounter's corrected weight, if it has one.
        height_cm: The encounter's corrected height, if it has one.

    Returns:
        How many note fields changed.
    """
    substitutions = []
    if weight_kg is not None:
        substitutions.append((_STATED_WEIGHT, f"{weight_kg:g}"))
    if height_cm is not None:
        substitutions.append((_STATED_HEIGHT, f"{height_cm:g}"))
    if weight_kg is not None and height_cm is not None:
        substitutions.append((_STATED_BMI, f"{body_mass_index(weight_kg, height_cm):.1f}"))
    body = event["note"]["note"]
    changed = 0
    for field, text in list(_note_fields(event)):
        rewritten = text
        for pattern, corrected in substitutions:
            rewritten = pattern.sub(lambda match: match.group(0).replace(match.group(1), corrected, 1), rewritten)
        if rewritten != text:
            body[field] = rewritten
            changed += 1
    return changed


# ==========================================================================
# THE WEIGHT SERIES
# ==========================================================================

def growth_weight(patient: Dict[str, Any], days_ago: float) -> float:
    """What a child of this patient's own centile weighed on an earlier date.

    Args:
        patient: The patient's biodata.
        days_ago: The date of interest.

    Returns:
        The expected weight in kilograms.
    """
    age_then = max(0.0, float(patient["age"]) - days_ago / DAYS_PER_YEAR)
    today_median, _ = median_size(min(float(patient["age"]), ADULT_AGE), patient["sex"])
    then_median, _ = median_size(age_then, patient["sex"])
    recorded = float(patient.get("weight_kg") or 0)
    centile = (recorded / today_median) if recorded and today_median else 1.0
    return then_median * centile


def _is_adult_at(patient: Dict[str, Any], days_ago: float) -> bool:
    return float(patient["age"]) - days_ago / DAYS_PER_YEAR >= ADULT_AGE


def believable_weights(patient: Dict[str, Any], series: Dict[float, float]) -> Dict[float, float]:
    """The patient's weight series with the readings that cannot be true corrected.

    Two things are corrected and nothing else: a reading far from everything else this adult
    has weighed, and a change between two visits too close together for a body to make. A
    child is held to their own growth centile instead.

    Args:
        patient: The patient's biodata.
        series: Weight in kilograms, keyed by how many days ago it was measured.

    Returns:
        The corrected series, keyed the same way.
    """
    corrected = dict(series)
    dates = sorted(corrected)
    adult_weights = [corrected[date] for date in dates if _is_adult_at(patient, date)]
    centre = statistics.median(adult_weights) if adult_weights else None
    for date in dates:
        if not _is_adult_at(patient, date):
            expected = growth_weight(patient, date)
            corrected[date] = round(min(expected * (1 + CHILD_TOLERANCE),
                                        max(expected * (1 - CHILD_TOLERANCE), corrected[date])), 1)
        elif centre is not None and abs(corrected[date] - centre) > OUTLIER_KG:
            corrected[date] = round(centre + (OUTLIER_KG if corrected[date] > centre else -OUTLIER_KG), 1)
    newest_first = sorted(dates, reverse=True)
    for _ in range(JUMP_PASSES):
        settled = True
        for older, newer in zip(newest_first, newest_first[1:]):
            gap = abs(older - newer)
            if gap >= JUMP_WINDOW_DAYS:
                continue
            allowed = max(MIN_JUMP_KG, MAX_JUMP_KG * gap / JUMP_WINDOW_DAYS)
            if abs(corrected[older] - corrected[newer]) > allowed:
                corrected[older] = round(corrected[newer]
                                         + (allowed if corrected[older] > corrected[newer] else -allowed), 1)
                settled = False
        if settled:
            break
    return corrected


# ==========================================================================
# THE PASS
# ==========================================================================

def reconcile_patient(events: List[Dict[str, Any]], patient: Dict[str, Any]) -> Counter:
    """Correct one patient's recorded heights and weights, and the prose that states them.

    Args:
        events: The patient's EMR events, updated in place.
        patient: The patient's biodata.

    Returns:
        Counts of what changed.
    """
    counts: Counter = Counter()
    dated = [(parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0, event) for event in events]
    series = {date: float((event.get("vitals") or {}).get("weight_kg"))
              for date, event in dated if (event.get("vitals") or {}).get("weight_kg") is not None}
    believable = believable_weights(patient, series) if series else {}
    weights = tuple(recorded_weights(events))
    for date, event in dated:
        vitals = event.get("vitals") or {}
        height = vitals.get("height_cm")
        weight = vitals.get("weight_kg")
        moved = False
        if height is not None:
            _, expected_height = size_on(patient, date, weights)
            if abs(float(height) - expected_height) > HEIGHT_TOLERANCE_CM:
                vitals["height_cm"] = expected_height
                counts["heights"] += 1
                moved = True
        if weight is not None and abs(believable[date] - float(weight)) > WEIGHT_TOLERANCE_KG:
            vitals["weight_kg"] = believable[date]
            counts["weights"] += 1
            moved = True
        if moved:
            counts["note_fields"] += restate_measurements(event, vitals.get("weight_kg"), vitals.get("height_cm"))
    return counts


def run_cohort(patients_file: str, emr_file: str, dry_run: bool) -> Counter:
    """Reconcile every encounter in one cohort.

    Args:
        patients_file: The cohort's patients file name.
        emr_file: The cohort's EMR file name.
        dry_run: When set, report without writing.

    Returns:
        Counts of corrected heights, weights and restated note fields.
    """
    patients = {patient["mrn_no"]: patient for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, events in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        counts.update(reconcile_patient(events, patient))
        for event in events:
            EMRTimelineEvent.model_validate(event)
    if not dry_run:
        (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, patients_file, emr_file in COHORTS:
        counts = run_cohort(patients_file, emr_file, arguments.dry_run)
        print(f"{name}: {counts['heights']} heights and {counts['weights']} weights corrected, "
              f"{counts['note_fields']} note fields restated to match")


if __name__ == "__main__":
    main()
