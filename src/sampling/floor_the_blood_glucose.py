"""
Stops a glucose being brought down past the point a patient survives.

A ketoacidosis is treated by bringing the glucose down, and the corpus writes the fall as a monitoring
series: 620, 540, 460, 380, 300, 230, 180, 150, 130, 110, 95, 80, 70, 60, 55 mg/dL and onward, 50, 45,
42, 38, 35, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14. The series was generated as a decline with no
floor under it, so by the third day the chart records a capillary glucose of 14 mg/dL -- 0.8 mmol/L,
which nobody is conscious at, let alone being discharged on.

Treatment does not work that way. Below about 14 mmol/L dextrose goes into the same drip, and the
target is held at 8 to 12 while the insulin keeps running. So a falling series now flattens as it
approaches that target instead of carrying on through the floor: each reading past the point of
crossing it closes most of the remaining gap, which keeps the fall the chart describes and keeps the
patient alive at the end of it.

Only blood matters here. A cerebrospinal fluid glucose of 0.3 mmol/L is the textbook finding in
bacterial meningitis, and 62 of the readings this would otherwise have caught are exactly that.

Usage:
    python src/sampling/floor_the_blood_glucose.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

GLUCOSE = re.compile(r"glucose", re.I)
LEADING_NUMBER = re.compile(r"^\s*(\d+(?:[.,]\d+)?)")
# Blood, not another fluid. A cerebrospinal, pleural, ascitic or urinary glucose runs on its own
# scale and a low one is a finding rather than a mistake.
ANOTHER_FLUID = re.compile(r"cerebrospinal|\bCSF\b|pleural|ascitic|peritoneal|synovial|urinalysis|urine", re.I)
# Below this the reading is lower than treatment would ever take it, so the fall settles here.
TOO_LOW_MMOL = 4.5
# How much of the gap to that floor each later reading keeps, so the series goes on falling as it
# approaches it instead of crossing it or climbing back.
KEEPS_OF_THE_GAP = 0.65
# A millimole per litre is 1/18 of a milligram per decilitre.
MG_PER_MMOL = 18.0
# With no unit, a figure this large can only be milligrams per decilitre.
BARE_FIGURE_IS_MG_ABOVE = 30.0
# A visit about a low glucose is measuring one, so nothing in it is raised. An insulin overdose, a
# sulfonylurea taken by a child and a cerebral malaria all present with a glucose under 3 mmol/L, and
# that reading is the diagnosis.
ABOUT_A_LOW_GLUCOSE = re.compile(r"hypoglyc|insulin overdose|sulfonylurea|sulphonylurea"
                                 r"|cerebral malaria|severe malaria|neonatal (?:hypoglyc|sepsis)", re.I)


def _value_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result opens with, or `None` when it records none."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return float(found.group(1).replace(",", "")) if found else None


def _is_mg(metric: Dict[str, Any]) -> bool:
    """Whether a reading is in milligrams per decilitre, including where it names no unit."""
    written = str(metric.get("observed_value") or "")
    unit = LEADING_NUMBER.sub("", written, count=1).strip().lower()
    value = _value_of(metric) or 0.0
    if "mg" in unit:
        return True
    if "mmol" in unit:
        return False
    return value > BARE_FIGURE_IS_MG_ABOVE


def _as_mmol(metric: Dict[str, Any]) -> Optional[float]:
    """One glucose in millimoles per litre, whichever unit the report wrote it in."""
    value = _value_of(metric)
    if value is None:
        return None
    return value / MG_PER_MMOL if _is_mg(metric) else value


def _written_as(metric: Dict[str, Any], mmol: float) -> str:
    """One glucose written back in the unit and shape the report used."""
    written = str(metric.get("observed_value") or "")
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    if _is_mg(metric):
        return f"{round(mmol * MG_PER_MMOL):g} {unit}".strip()
    return f"{mmol:.1f} {unit}".strip()


def blood_glucoses_in(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every blood glucose the visit reports, in the order the record holds them.

    Args:
        event: The visit.

    Returns:
        The metrics, those from another fluid left out.
    """
    found = []
    for panel in event.get("lab_results") or []:
        if ANOTHER_FLUID.search(str(panel.get("panel_name") or "")):
            continue
        for metric in panel.get("metrics") or []:
            name = str(metric.get("name") or "")
            if GLUCOSE.search(name) and not ANOTHER_FLUID.search(name) and _as_mmol(metric) is not None:
                found.append(metric)
    return found


def floored(readings: List[Dict[str, Any]]) -> int:
    """Flatten a falling glucose series as it reaches the treatment target, in place.

    Args:
        readings: The visit's blood glucoses, in the order the record holds them.

    Returns:
        How many readings were raised.
    """
    raised = 0
    standing: Optional[float] = None
    for metric in readings:
        value = _as_mmol(metric)
        if value is None:
            continue
        if value >= TOO_LOW_MMOL:
            # A reading treatment could have produced. It stands, and it is what the next one falls
            # from if that one would go through the floor.
            standing = value
            continue
        if standing is None:
            # Nothing higher came before it in this visit, so it is a glucose somebody measured
            # rather than a series driven through the floor. It is the finding, and it stands.
            continue
        standing = TOO_LOW_MMOL + (standing - TOO_LOW_MMOL) * KEEPS_OF_THE_GAP
        metric["observed_value"] = _written_as(metric, standing)
        raised += 1
    return raised


def floor_cohort(cohort: str, dry_run: bool) -> Counter:
    """Put a floor under every falling glucose series in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of readings raised, by patient.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        for event in emr.get(patient["mrn_no"]) or []:
            if ABOUT_A_LOW_GLUCOSE.search(json.dumps(event, ensure_ascii=False)):
                continue
            raised = floored(blood_glucoses_in(event))
            if raised:
                tally[patient["mrn_no"]] += raised
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Stops a glucose being brought down past the point a patient survives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = floor_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} readings raised across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
