"""
Lets a weight that never changes move the way a real one does.

Two hundred and sixty records report the same weight at every visit, to the same decimal place, across
years: 78.0 kg at thirty visits over eight years. Nothing in medicine is that still. A scale reads a
little differently each time, clothes differ, the day's fluid differs, and a body drifts. An unmoving
figure is the mark of a weight written once and copied, and a model trained on it learns that weight
is a property of a patient rather than a measurement.

So each of these visits is given a gentle walk about the weight the record holds, bounded by a
kilogram and a half either side, reproducible from the record number. It stays a walk rather than
noise, because a weight that jumped about at random would be as wrong as one that never moved, and it
stays inside what the rate rule allows between any two visits. The patient's own recorded weight stays
the centre of it, so nothing about who they are changes.

A record whose notes do arithmetic on the weight is left alone: where a note says the weight sits
three kilograms above the usual one, moving the weight makes the note untrue, and seven records say
something of that kind. A note that simply calls the weight stable keeps its meaning, because a walk
of a kilogram either way is what a stable weight looks like. A note stating a body mass index has it
recomputed, and every place the figure is written in words moves with it.

Usage:
    python src/sampling/let_the_weight_move.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.hold_the_weight_to_its_rate import (
    AS_A_NOTE_WRITES_IT,
    _as_the_record_writes_it,
    _weighings_of,
    allowance_between,
)
from sampling.redraw_the_shared_panel import (
    Restated,
    _restate_the_timeline,
    _restate_throughout,
    restate_the_pilot_extract,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# A record this short says nothing about whether a weight moves.
ENOUGH_VISITS_TO_TELL = 4
# How far either side of the recorded weight the walk may wander.
WANDERS_BY_KG = 1.5
# How far one visit moves from the one before it. Small enough to read as a walk rather than noise.
STEPS_BY_KG = 0.6
# A note that works something out from the weight it records. Moving the weight makes it untrue, and
# only prose could settle that, so the record is left as it is.
WORKS_FROM_THE_WEIGHT = re.compile(
    r"(?:≈|~|approximately|about|roughly)?\s*\d+(?:\.\d+)?\s*kg\s+"
    r"(?:above|below|up|down|more|less|higher|lower|heavier|lighter|from)"
    r"|weight\s+(?:gain|loss)\s*(?:of)?\s*\d+(?:\.\d+)?\s*kg"
    r"|(?:gained|lost)\s+\d+(?:\.\d+)?\s*kg", re.I)
A_BODY_MASS_INDEX = re.compile(r"(\bBMI\b[^.\n\d]{0,20}?)(\d{2}(?:\.\d)?)", re.I)
# A body mass index is the weight over the square of the height in metres.
CENTIMETRES_PER_METRE = 100.0


def never_moves(events: List[Dict[str, Any]]) -> bool:
    """Whether every visit in a record reports the very same weight.

    Args:
        events: The patient's encounters.

    Returns:
        Whether the weight is a copy rather than a measurement.
    """
    weighings = _weighings_of(events)
    if len(weighings) < ENOUGH_VISITS_TO_TELL:
        return False
    return len({weighing.weight for weighing in weighings}) == 1


def works_from_the_weight(events: List[Dict[str, Any]]) -> bool:
    """Whether any note in the record works something out from the weight it records."""
    return any(WORKS_FROM_THE_WEIGHT.search(json.dumps({key: value for key, value in event.items()
                                                        if key != "lab_results"}, ensure_ascii=False))
               for event in events)


def _wander(seed: str, visits: int) -> List[float]:
    """A gentle walk about zero, the same every time for the same record.

    Args:
        seed: The record number the walk is reproducible from.
        visits: How many weights the walk has to cover.

    Returns:
        One offset per visit, in kilograms, none further than `WANDERS_BY_KG` from zero.
    """
    offsets: List[float] = []
    standing = 0.0
    for step in range(visits):
        digest = int(hashlib.sha256(f"{seed}|{step}".encode("utf-8")).hexdigest()[:8], 16)
        standing += (digest % 1001 / 500.0 - 1.0) * STEPS_BY_KG
        standing = max(-WANDERS_BY_KG, min(WANDERS_BY_KG, standing))
        offsets.append(round(standing, 1))
    return offsets


def moved(mrn: str, patient: Dict[str, Any],
          events: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Give one record's unmoving weight a walk, in place.

    Args:
        mrn: The patient's record number, which the walk is drawn from.
        patient: The patient, read for the height a body mass index needs.
        events: The patient's encounters, corrected in place.

    Returns:
        The encounter and the figures that changed in it, one entry per weight moved.
    """
    weighings = _weighings_of(events)
    offsets = _wander(mrn, len(weighings))
    changed = []
    for weighing, offset in zip(weighings, offsets):
        settled = round(weighing.weight + offset, 1)
        if settled == weighing.weight:
            continue
        restatements = _rewritten(weighing.event, weighing.weight, settled, patient)
        changed.append((weighing.event, restatements))
    return changed


def _rewritten(event: Dict[str, Any], was: float, now: float,
               patient: Dict[str, Any]) -> List[Restated]:
    """Write one weight, and anything the note works out from it, in place."""
    (event.get("vitals") or {})["weight_kg"] = now
    restatements = [Restated(AS_A_NOTE_WRITES_IT, "kg", _as_the_record_writes_it(was),
                             _as_the_record_writes_it(now))]
    return restatements + _recomputed_body_mass_index(event, now, patient)


def _recomputed_body_mass_index(event: Dict[str, Any], weight: float,
                               patient: Dict[str, Any]) -> List[Restated]:
    """Recompute a body mass index the note states, so it still follows from the weight."""
    height = patient.get("height_cm")
    note = (event.get("note") or {}).get("note") or {}
    if not isinstance(height, (int, float)) or not height:
        return []
    wanted = weight / (float(height) / CENTIMETRES_PER_METRE) ** 2
    restatements = []
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        found = A_BODY_MASS_INDEX.search(written)
        if not found or abs(float(found.group(2)) - wanted) < 0.05:
            continue
        note[field] = A_BODY_MASS_INDEX.sub(lambda match: f"{match.group(1)}{wanted:.1f}", written)
        restatements.append(Restated(("bmi", "body mass index"), "", found.group(2), f"{wanted:.1f}"))
    return restatements


def stays_within_the_rate(events: List[Dict[str, Any]]) -> bool:
    """Whether a record's weights are still within what the rate between visits allows."""
    weighings = _weighings_of(events)
    return all(abs(later.weight - earlier.weight)
               <= allowance_between(earlier.days_ago - later.days_ago, later.event)
               for earlier, later in zip(weighings, weighings[1:]))


def move_cohort(cohort: str, dry_run: bool) -> Dict[Tuple[str, int], List[Restated]]:
    """Let every unmoving weight in one cohort move.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Visit to the figures that changed in it.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Dict[Tuple[str, int], List[Restated]] = {}
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        if not never_moves(events) or works_from_the_weight(events):
            continue
        for event, restatements in moved(patient["mrn_no"], patient, events):
            changed[(patient["mrn_no"], event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def main() -> None:
    """Lets a weight that never changes move the way a real one does."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        changed = move_cohort(cohort, arguments.dry_run)
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {len(changed)} weights moved across {len(patients)} patients")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
