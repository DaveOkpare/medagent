"""
Makes a weight fall where the record says the patient is losing it.

Fifty-five records state weight loss and then weigh the patient the same on every visit. One carries
101.1 kg on all eleven visits beside a note reporting "a three-week history of marked weight loss,
oral thrush and watery diarrhoea"; another is diagnosed "Significant unintentional weight loss under
evaluation (severe)" while the scale reads 68, 70, 70, 70, 68 for two years.

A denial is not a statement. Most mentions of weight loss in these notes are the patient denying it
among a list of other things they do not have, and a frozen weight beside one of those is correct.
Only a visit that states the loss in its own sentence counts.

Where it is stated, the weight falls from that visit onward, at a rate a wasting illness takes and
no faster, and by no more of the body than such an illness takes. The pass that holds a weight to
the rate a body can change it at has to agree with the result, so it is run afterwards and left to
settle anything this overshot.

Usage:
    python src/sampling/let_the_weight_follow_the_loss.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.hold_the_weight_to_its_rate import (
    TISSUE_CHANGES_AT_MOST_PER_DAY,
    Weighing,
    _as_the_record_writes_it,
)
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# A clause that denies what follows rather than recording it.
DENIED = re.compile(r"\b(?:denies|denied|deny|no|without|negative for|nil|not|nor)\b", re.I)
# The record stating that the patient is losing weight.
# "Wasting" on its own is not it: a thenar eminence wastes in carpal tunnel syndrome and the
# patient's weight is beside the point.
LOSS_IS_STATED = re.compile(r"(?:progressive|unintentional|unintended|marked|significant|severe)\s+weight loss|"
                            r"\bweight loss\b[^.]{0,30}\b(?:over|for|during|since)\b|losing weight|"
                            r"has lost \d+\s*kg|\bcachexia\b|\bcachectic\b|HIV wasting", re.I)

# A weight that never moves across this many visits is a figure nobody re-measured. What matters is
# the whole run, not one repeated value: a record reading 68, 70, 73.5, 65, 58 is being weighed,
# whatever any one of those figures repeats.
FROZEN_ACROSS_VISITS = 8
A_FROZEN_RUN_SPANS_KG = 1.0
A_WEIGHT_IS_THE_SAME_WITHIN_KG = 0.05
# What a wasting illness takes: a fraction of the body over the whole episode, and never faster than
# tissue changes at all.
A_WASTING_ILLNESS_TAKES = 0.09
LOSES_AT_MOST_PER_DAY = TISSUE_CHANGES_AT_MOST_PER_DAY
# Below this a body is not a body, whatever the arithmetic says.
NOBODY_WEIGHS_UNDER_KG = 28.0


def _sections(encounter: Dict[str, Any]) -> List[str]:
    """The written note's sections."""
    return [str(value) for value in ((encounter.get("note") or {}).get("note") or {}).values()
            if isinstance(value, str)]


def _everything_said(encounter: Dict[str, Any]) -> List[str]:
    """The note and the diagnoses, which are both places the loss may be stated."""
    return _sections(encounter) + [item.get("name") or "" for item
                                   in (encounter.get("metadata") or {}).get("diagnoses") or []]


def states_the_loss(encounter: Dict[str, Any]) -> bool:
    """Whether this visit records the patient losing weight, as opposed to denying it.

    Args:
        encounter: The visit, read for its note and its diagnoses.

    Returns:
        Whether the loss is stated in a sentence of its own.
    """
    for text in _everything_said(encounter):
        for found in LOSS_IS_STATED.finditer(text):
            sentence = text.rfind(".", 0, found.start()) + 1
            if not DENIED.search(text[sentence:found.start()]):
                return True
    return False


def weighings_of(encounters: List[Dict[str, Any]]) -> List[Weighing]:
    """Every weight in one record, oldest first."""
    found = []
    for encounter in encounters:
        days = parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        if days is not None and weight:
            found.append(Weighing(days, float(weight), encounter))
    return sorted(found, key=lambda item: -item.days_ago)


def is_frozen(weighings: List[Weighing]) -> bool:
    """Whether a run of weights never moves across enough visits for that to be a measurement.

    Args:
        weighings: The patient's weights, oldest first.

    Returns:
        Whether the whole run sits inside a kilogram.
    """
    if len(weighings) < FROZEN_ACROSS_VISITS:
        return False
    weights = [weighing.weight for weighing in weighings]
    return max(weights) - min(weights) <= A_FROZEN_RUN_SPANS_KG


def states_a_loss_anywhere(weighings: List[Weighing]) -> bool:
    """Whether any visit in the run records the patient losing weight."""
    return any(states_the_loss(weighing.event) for weighing in weighings)


def the_decline_across(weighings: List[Weighing]) -> float:
    """How much weight the episode takes in total, from the first visit to the last.

    Args:
        weighings: The patient's weights, oldest first.

    Returns:
        The kilograms lost across the run.
    """
    span = weighings[0].days_ago - weighings[-1].days_ago
    return min(LOSES_AT_MOST_PER_DAY * span, weighings[0].weight * A_WASTING_ILLNESS_TAKES)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Let the weight fall across a run the record says the patient was losing weight through.

    The decline is spread over the whole run rather than applied from one visit onward, so what
    comes out is a patient weighed every few months who weighs a little less each time.

    Args:
        patient: The patient, whose own baseline weight moves with the record.
        encounters: Their whole record, corrected in place.

    Returns:
        How many weights were moved.
    """
    weighings = weighings_of(encounters)
    if not is_frozen(weighings) or not states_a_loss_anywhere(weighings):
        return 0
    span = weighings[0].days_ago - weighings[-1].days_ago
    if span <= 0:
        return 0
    taken, from_weight, moved = the_decline_across(weighings), weighings[0].weight, 0
    for weighing in weighings:
        elapsed = weighings[0].days_ago - weighing.days_ago
        wanted = max(NOBODY_WEIGHS_UNDER_KG, round(from_weight - taken * elapsed / span, 1))
        if abs(wanted - weighing.weight) <= A_WEIGHT_IS_THE_SAME_WITHIN_KG:
            continue
        _write(patient, weighing, wanted)
        moved += 1
    if moved:
        patient["weight_kg"] = weighings[-1].weight
    return moved


def _write(patient: Dict[str, Any], weighing: Weighing, wanted: float) -> None:
    """Put one weight into the record, and into whatever the note said about it."""
    from sampling.redraw_the_shared_panel import Restated

    was = _as_the_record_writes_it(weighing.weight)
    (weighing.event.get("vitals") or {})["weight_kg"] = wanted
    weighing.weight = wanted
    restated = [Restated(("weight", "wt", "weighs", "weighing"), "kg", was,
                         _as_the_record_writes_it(wanted))]
    _restate_throughout(weighing.event, restated)
    _restate_the_timeline(patient, weighing.event, restated)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's frozen weights."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    weights = people = 0
    for patient in patients:
        moved = settled(patient, emr.get(patient["mrn_no"]) or [])
        weights += moved
        people += bool(moved)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return {"weights moved": weights, "patients": people}


def main() -> None:
    """Let every weight follow the loss its own record states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
