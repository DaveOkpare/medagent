"""
Puts a child's weight back on the line their own record draws.

Every visit written for a gap in the record was written from a plan that knew nothing about what the
child weighed at the visits either side of it, so three of them carry a weight the growth curve cannot
reach: a toddler at 11.3 kg between two visits a month apart that weighed him at 7.5 and 7.9, a boy at
52 kg between two that weighed him at 45.

The weight is the part that is wrong, and the record itself says what it should have been: the visits
before and after were real measurements, and the day in between falls on the line between them. The
figure is restated wherever the note quotes it, so the observation and the prose agree.

Usage:
    python src/sampling/settle_child_weights.py [--dry-run]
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

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The observation line's own weight: the word, then the figure it records. Only a figure this sentence
# introduces is restated, so "he has lost 4 kg since he weighed 52 kg" keeps both of its numbers.
WEIGHT_RECORDED = re.compile(r"(weight[^.\n]{0,16}?)(\d+(?:\.\d+)?)(\s*kg\b)", re.I)
PLACES = 1


def settle_weights(record: checks.PatientRecord, events: List[Dict[str, Any]], tally: Counter) -> int:
    """Bring every weight that swings off one child's growth curve back onto it.

    Args:
        record: The patient as the viewer reads them.
        events: The patient's encounters, corrected in place.
        tally: Counter of what was settled, updated in place.

    Returns:
        How many weights were restated.
    """
    changed = 0
    for index, weight in _weights_off_the_curve(record).items():
        event = next((item for item in events if item["metadata"]["event_index"] == index), None)
        if event is None:
            continue
        recorded = (event.get("vitals") or {}).get("weight_kg")
        event.setdefault("vitals", {})["weight_kg"] = weight
        _restate_in_note(event, recorded, weight)
        tally[f"a weight of {recorded} kg where the record draws {weight} kg"] += 1
        changed += 1
    return changed


def _weights_off_the_curve(record: checks.PatientRecord) -> Dict[int, float]:
    """The visits whose weight the record's own neighbouring measurements contradict.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        Event index to the weight the neighbouring visits put on that day.
    """
    weighed = sorted((visit for visit in record.encounters
                      if visit.weight_kg and 0 <= visit.age < checks.rules.CHILD_MAX_AGE),
                     key=lambda visit: visit.days)
    wanted: Dict[int, float] = {}
    for place, visit in enumerate(weighed):
        if place == 0 or place == len(weighed) - 1:
            continue
        before, after = weighed[place - 1], weighed[place + 1]
        expected = _between(before, after, visit.days)
        if expected is None:
            continue
        swings = any(visit.node in finding.nodes for finding in checks.check_child_growth(record, checks.CohortContext())
                     if finding.code == "child_weight_swing")
        if swings and abs(visit.weight_kg - expected) > abs(before.weight_kg - after.weight_kg):
            wanted[visit.index] = round(expected, PLACES)
    return wanted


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
        settle_weights(checks.build_record(patient, events, {}), events, tally)
    if not dry_run:
        (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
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
