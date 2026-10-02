"""
Gives a hyperosmolar state the glucose that defines it.

A hyperosmolar hyperglycaemic state is a diagnosis made on a number: a blood glucose above about
33 mmol/L, or 600 mg/dL, with a raised osmolality and no real ketosis. Thirty visits in the main
cohort and twelve in eval carry the diagnosis with a glucose of 24.6 mmol/L -- the same figure over
and over, which is the corpus's own template rather than a reading. At 24.6 the patient has
hyperglycaemia and does not have the state the note names.

The presenting glucose is redrawn above the threshold, inside the range these patients really
present at, drawn from the record number so that the figure varies with the patient instead of being
one number repeated across forty records. The readings after it are
carried up by the same proportion, so a glucose coming down on treatment still comes down by the same
steps. Where the record reports an osmolality it follows the new glucose, because the osmolality is
arithmetic on it and the sodium beside it.

A visit whose glucose already meets the threshold is left exactly as it is.

Usage:
    python src/sampling/meet_the_hyperosmolar_threshold.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from sampling.floor_the_blood_glucose import (
    MG_PER_MMOL,
    _as_mmol,
    _value_of,
    _written_as,
    blood_glucoses_in,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

HYPEROSMOLAR = re.compile(r"hyperosmolar|\bHHS\b|hyperglyc(?:ae)?mic hyperosmolar", re.I)
OSMOLALITY = re.compile(r"osmolal", re.I)
SODIUM = re.compile(r"^sodium|sodium \(|\bNa\+?\b", re.I)
# What the diagnosis requires, and where these patients actually present.
THRESHOLD_MMOL = 33.3
PRESENTS_BETWEEN = (34.0, 50.0)
STEPS = 32
# An effective osmolality is twice the sodium plus the glucose.
SODIUM_SHARE = 2.0


def _within_the_band(key: str) -> float:
    """Where in its band a value sits, reproducibly from the key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def names_the_state(event: Dict[str, Any]) -> bool:
    """Whether this visit's own diagnoses name a hyperosmolar hyperglycaemic state."""
    return bool(HYPEROSMOLAR.search(json.dumps(event["metadata"].get("diagnoses") or [],
                                               ensure_ascii=False)))


def _highest(readings: List[Dict[str, Any]]) -> Optional[float]:
    """The highest glucose the visit reports, in millimoles per litre."""
    found = [_as_mmol(metric) for metric in readings if _as_mmol(metric) is not None]
    return max(found) if found else None


def meet(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Lift every hyperosmolar visit's glucose to the threshold the diagnosis needs, in place.

    Args:
        patient: The patient, read for the record number the draw is seeded from.
        events: The patient's encounters, corrected in place.

    Returns:
        How many readings were lifted.
    """
    lifted = 0
    for event in events:
        if not names_the_state(event):
            continue
        readings = blood_glucoses_in(event)
        highest = _highest(readings)
        if highest is None or highest >= THRESHOLD_MMOL:
            continue
        low, high = PRESENTS_BETWEEN
        key = f"{patient.get('mrn_no')}|{event['metadata'].get('event_index')}"
        presenting = low + (high - low) * _within_the_band(key)
        climb = presenting / highest
        for metric in readings:
            value = _as_mmol(metric)
            if value is None:
                continue
            metric["observed_value"] = _written_as(metric, value * climb)
            metric["is_abnormal"] = True
            lifted += 1
        _follow_with_the_osmolality(event)
    return lifted


def _follow_with_the_osmolality(event: Dict[str, Any]) -> None:
    """Recompute any reported osmolality from the sodium and the glucose beside it.

    Args:
        event: The visit, corrected in place.
    """
    for panel in event.get("lab_results") or []:
        sodium = next((_value_of(metric) for metric in panel.get("metrics") or []
                       if SODIUM.search(str(metric.get("name") or "")) and _value_of(metric)), None)
        glucose = next((_as_mmol(metric) for metric in panel.get("metrics") or []
                        if re.search(r"glucose", str(metric.get("name") or ""), re.I)
                        and _as_mmol(metric) is not None), None)
        if sodium is None or glucose is None:
            continue
        for metric in panel.get("metrics") or []:
            if not OSMOLALITY.search(str(metric.get("name") or "")) or _value_of(metric) is None:
                continue
            written = str(metric.get("observed_value") or "")
            unit = re.sub(r"^\s*\d+(?:[.,]\d+)?", "", written, count=1).strip()
            metric["observed_value"] = f"{round(SODIUM_SHARE * sodium + glucose)} {unit}".strip()
            metric["is_abnormal"] = True


def meet_cohort(cohort: str, dry_run: bool) -> Counter:
    """Lift every hyperosmolar glucose in one cohort to the threshold.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of readings lifted, by patient.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        lifted = meet(patient, emr.get(patient["mrn_no"]) or [])
        if lifted:
            tally[patient["mrn_no"]] = lifted
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Gives a hyperosmolar state the glucose that defines it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = meet_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} readings lifted across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
