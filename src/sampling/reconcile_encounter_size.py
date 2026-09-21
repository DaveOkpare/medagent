"""
Makes every encounter record the height and weight the patient actually had that day.

An adult does not grow, and a child grows along a curve, but encounters written before the
corpus had one rule for body size recorded whatever height the generation happened to
produce -- so a 40-year-old's chart can show 176 cm at one visit and 183 cm at the next.
Anything an assistant is asked to read back and reason from cannot contradict itself like
that, and a BMI computed from the wrong height is wrong twice over.

This pass puts `sampling/body_weight_coherence.size_on` in charge: an adult's height is their
recorded height at every visit, a child's follows their own growth centile to the date of the
visit, and a measured weight -- which is a real observation, not a derived one -- is left
exactly as recorded. Any BMI the note states is recomputed from the corrected numbers.

Usage:
    python src/sampling/reconcile_encounter_size.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.body_weight_coherence import body_mass_index, recorded_weights, size_on
from schema.EMR import EMRTimelineEvent

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORTS: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)
# Heights within this of the expected value are the same measurement, rounded differently.
HEIGHT_TOLERANCE_CM = 1.0
_STATED_BMI = re.compile(r"\bBMI\s+(\d{1,2}(?:\.\d)?)", re.I)


def _note_fields(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    body = (event.get("note") or {}).get("note")
    if isinstance(body, dict):
        for field, text in body.items():
            if isinstance(text, str) and text:
                yield field, text


def restate_bmi(event: Dict[str, Any], weight_kg: float, height_cm: float) -> int:
    """Rewrite any BMI the note states so it follows from the corrected height and weight.

    Args:
        event: The EMR event, whose note is updated in place.
        weight_kg: The encounter's recorded weight.
        height_cm: The corrected height.

    Returns:
        How many note fields changed.
    """
    corrected = f"{body_mass_index(weight_kg, height_cm):.1f}"
    body = event["note"]["note"]
    changed = 0
    for field, text in list(_note_fields(event)):
        rewritten = _STATED_BMI.sub(lambda match: match.group(0).replace(match.group(1), corrected), text)
        if rewritten != text:
            body[field] = rewritten
            changed += 1
    return changed


def reconcile_event(event: Dict[str, Any], patient: Dict[str, Any], weights: Tuple) -> Counter:
    """Correct one encounter's recorded height, and any BMI that followed from it.

    Args:
        event: The EMR event, updated in place.
        patient: The patient's biodata.
        weights: The patient's measured weights, which are left alone.

    Returns:
        Counts of what changed.
    """
    vitals = event.get("vitals") or {}
    recorded_height = vitals.get("height_cm")
    counts: Counter = Counter()
    if recorded_height is None:
        return counts
    days_ago = parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
    _, expected_height = size_on(patient, days_ago, weights)
    if abs(float(recorded_height) - expected_height) <= HEIGHT_TOLERANCE_CM:
        return counts
    vitals["height_cm"] = expected_height
    counts["heights"] += 1
    weight = vitals.get("weight_kg")
    if isinstance(weight, (int, float)):
        counts["bmi_fields"] += restate_bmi(event, float(weight), expected_height)
    return counts


def run_cohort(patients_file: str, emr_file: str, dry_run: bool) -> Counter:
    """Reconcile every encounter in one cohort.

    Args:
        patients_file: The cohort's patients file name.
        emr_file: The cohort's EMR file name.
        dry_run: When set, report without writing.

    Returns:
        Counts of corrected heights and restated BMIs.
    """
    patients = {patient["mrn_no"]: patient for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, events in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        weights = tuple(recorded_weights(events))
        for event in events:
            counts.update(reconcile_event(event, patient, weights))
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
        print(f"{name}: {counts['heights']} encounter heights corrected, {counts['bmi_fields']} stated BMIs restated")


if __name__ == "__main__":
    main()
