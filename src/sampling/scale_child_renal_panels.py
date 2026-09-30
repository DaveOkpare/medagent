"""
Judges a child's kidney results against a child's range, not an adult's.

Thirty-eight renal panels in twenty-six children under twelve carry an adult's numbers. A
three-year-old's ingestion admission reports a creatinine of 495 micromoles and an estimated
filtration rate of 15 -- end-stage kidney failure, in a toddler, treated with a dextrose drip and
never mentioned again. A ten-year-old's gastroenteritis carries 188. These came from panels written
against the adult reference range, and a child's kidneys clear a smaller body: the whole range sits
lower, so the number is not merely mislabelled, it is one the child's own physiology cannot produce.

Each result is moved to the same distance outside the child's range as it sat outside the adult's, so
a kidney injury stays a kidney injury of the same severity and the visit still describes what it was
about. The range printed beside it becomes the child's, the filtration rate is recomputed by
Schwartz's bedside equation rather than the adult CKD-EPI, and the figures the note quotes follow.

Usage:
    python src/sampling/scale_child_renal_panels.py [--dry-run]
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
from data.emr_refinement_seeds import canonical_panel
from data.lab_panels import parameter_named
from data.lab_values import outside_range, reading
from data.paediatric_reference import (ADULT_FROM_AGE, FILTRATION_CEILING, as_far_outside,
                                       ceiling_for, filtration_rate,
                                       was_chosen_on_the_adult_scale, written_range)
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

DAYS_PER_YEAR = 365.25
# The parameters whose range a child's age moves, and the one computed from them.
SCALED = ("Creatinine", "Urea")
FILTRATION = "Estimated Glomerular Filtration Rate"
RENAL_PANEL = "Electrolytes and Renal Function"
# How much higher than a child's own ceiling the printed range may sit and still be a child's. Ranges
# differ a little between laboratories, and this is wide enough for that and narrow enough to catch an
# adult range printed for a four-year-old.
RANGE_TOLERANCE = 1.15
# How a figure appears in the prose, so a restated result does not leave the note quoting the old one.
MEASUREMENT = "{figure}"


def age_at(patient: Dict[str, Any], event: Dict[str, Any]) -> float:
    """How old the patient was on the day of this visit."""
    when = days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0
    return float(patient.get("age") or 0.0) - abs(when) / DAYS_PER_YEAR


def scale_panels(patient: Dict[str, Any], events: List[Dict[str, Any]], tally: Counter) -> int:
    """Move one child's kidney results onto a child's range.

    Args:
        patient: The patient, read for their age and height.
        events: The patient's encounters, corrected in place.
        tally: Counter of what was scaled, updated in place.

    Returns:
        How many panels were scaled.
    """
    scaled = 0
    for event in events:
        age = age_at(patient, event)
        if age >= ADULT_FROM_AGE:
            continue
        for panel in event.get("lab_results") or []:
            if canonical_panel(str(panel.get("panel_name") or "")) != RENAL_PANEL:
                continue
            restated = _restated(panel, age, patient)
            if restated:
                _requote(event, restated)
                tally[f"a child's renal panel written against an adult's range (age {age:.0f})"] += 1
                scaled += 1
    return scaled


def _restated(panel: Dict[str, Any], age: float, patient: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """Move every scalable result of one panel onto the child's range, and report what changed.

    Args:
        panel: One laboratory report, corrected in place.
        age: How old the child was at the visit.
        patient: The patient, read for the height Schwartz's equation needs.

    Returns:
        Analyte name to (as written, as restated), empty when the panel already reads as a child's.
    """
    if not _written_for_an_adult(panel, age):
        return {}
    moved: Dict[str, Tuple[str, str]] = {}
    creatinine = None
    for metric in panel.get("metrics") or []:
        parameter = parameter_named(metric.get("name"), RENAL_PANEL)
        value = reading(metric.get("observed_value"))
        if parameter not in SCALED or value is None:
            continue
        # The range printed beside a child's result is always the child's; the number moves only when
        # it is one the adult scale reached.
        scaled = (as_far_outside(value, parameter, age)
                  if was_chosen_on_the_adult_scale(value, parameter, age) else value)
        if scaled is None:
            continue
        moved[str(metric.get("name"))] = _rewrite(metric, scaled, written_range(parameter, age))
        if parameter == "Creatinine":
            creatinine = scaled
    if creatinine is not None:
        moved.update(_recompute_filtration(panel, creatinine, patient))
    return moved


def _written_for_an_adult(panel: Dict[str, Any], age: float) -> bool:
    """Whether this panel was judged against an adult's range rather than the child's.

    The tell is the range the report prints, not the value: a creatinine of thirty is normal in a
    toddler and would be wrong to move, while a report printing "53-106 umol/L" beside a
    four-year-old's creatinine was written against the wrong range whatever the number is.

    Args:
        panel: One laboratory report.
        age: How old the child was at the visit.

    Returns:
        Whether the report's own range belongs to an adult.
    """
    for metric in panel.get("metrics") or []:
        parameter = parameter_named(metric.get("name"), RENAL_PANEL)
        if parameter not in SCALED:
            continue
        printed = _upper_limit(str(metric.get("reference_range") or ""))
        expected = ceiling_for(parameter, age)
        if printed and expected and printed > expected * RANGE_TOLERANCE:
            return True
    return False


def _upper_limit(written: str) -> Optional[float]:
    """The top of a reference range as the report prints it."""
    found = re.search(r"-\s*(\d+(?:\.\d+)?)", written)
    return float(found.group(1)) if found else None


def _rewrite(metric: Dict[str, Any], value: float, reference: Optional[str]) -> Tuple[str, str]:
    """Put one result and its range on the child's scale, and report what it was and became."""
    written = str(metric.get("observed_value") or "")
    figure = f"{value:.1f}".rstrip("0").rstrip(".") if value < 10 else f"{round(value):g}"
    settled = re.sub(r"^\s*-?\d[\d,]*(?:\.\d+)?", figure, written, count=1)
    metric["observed_value"] = settled
    if reference:
        metric["reference_range"] = reference
    metric["is_abnormal"] = bool(outside_range(settled, metric.get("reference_range")))
    return written, settled


def _recompute_filtration(panel: Dict[str, Any], creatinine: float,
                          patient: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """Work the filtration rate out again by the equation paediatrics uses."""
    height = float(patient.get("height_cm") or 0.0)
    rate = filtration_rate(creatinine, height)
    if rate is None:
        return {}
    for metric in panel.get("metrics") or []:
        if parameter_named(metric.get("name"), RENAL_PANEL) == FILTRATION:
            return {str(metric.get("name")): _rewrite(metric, rate, f">{FILTRATION_CEILING:g} mL/min/1.73m2")}
    return {}


def _requote(event: Dict[str, Any], restated: Dict[str, Tuple[str, str]]) -> None:
    """Rewrite the figures the note quotes for the results that moved.

    Args:
        event: The encounter whose note is corrected in place.
        restated: Analyte name to (as written, as restated).
    """
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        for before, after in restated.values():
            first, second = reading(before), reading(after)
            if first is None or second is None:
                continue
            quoted = re.compile(rf"(?<![\d.]){re.escape(f'{first:g}')}(?![\d.])")
            written = quoted.sub(f"{second:g}", written)
        note[field] = written


def scale_cohort(cohort: str, dry_run: bool) -> Counter:
    """Move every child's kidney results in one cohort onto a child's range.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was scaled.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        scale_panels(patient, emr.get(patient["mrn_no"]) or [], tally)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Judges every child's kidney results against a child's range."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = scale_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} panels scaled")
        for reason, count in tally.most_common(8):
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
