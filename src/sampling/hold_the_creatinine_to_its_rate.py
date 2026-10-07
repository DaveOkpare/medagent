"""
Makes the creatinine on a report give the filtration rate printed beside it.

A filtration rate is not a measurement. It is arithmetic on the creatinine, the age and the sex,
and a laboratory prints the two together because one is derived from the other. In a hundred and
thirty-one records they disagree: a sixteen-year-old is reported filtering at 81 with a creatinine
of 6.6 mg/dL, which is a dialysis figure, and a one-year-old filtering at 30 with a creatinine of
69, which is normal for his height.

The rate is what the rest of the record is built on -- the staging, the drug choices, the course the
kidney is held to -- so the rate stays and the creatinine is recomputed from it. For an adult that
is the CKD-EPI equation and for a child Schwartz's, which the corpus already chooses between by age,
and the creatinine is written back in whatever unit the report used.

Usage:
    python src/sampling/hold_the_creatinine_to_its_rate.py [--dry-run]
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
from data.derived_results import _filtration_for
from sampling.hold_the_kidney_on_its_level import (
    A_FILTRATION_RATE,
    CREATININE,
    _as_written,
    _value_of,
)
from sampling.redraw_the_shared_panel import Restated, _figure_and_unit, _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# How far the printed rate and the rate the creatinine implies may differ before the report is
# contradicting itself. A laboratory rounds, and two equations disagree at the edges; a fifth is
# wider than any rounding and narrower than any real disagreement.
AGREES_WITHIN = 0.20
# The units a serum creatinine is reported in. A figure in milligrams per millimole or per gram is
# an albumin-to-creatinine ratio from a urine sample, which says nothing about filtration and must
# not be rewritten as though it did.
SERUM_UNITS = ("umol/l", "\u00b5mol/l", "mg/dl")
A_URINE_RATIO = re.compile(r"ratio|albumin|protein", re.I)
# A serum creatinine reported without its unit. Nothing alive has 20 micromoles per litre and
# nothing has 20 milligrams per decilitre either, so the magnitude says which was meant.
A_FIGURE_THIS_SMALL_IS_MG_PER_DL = 20.0
# Below this a milligram-per-decilitre figure needs two decimal places to mean anything.
A_MILLIGRAM_PER_DECILITRE = 1.0
# The range a serum creatinine is searched within, in micromoles per litre: from a small child's to
# a figure no living kidney reaches.
A_CREATININE_LIES_BETWEEN = (5.0, 3000.0)
SEARCHES = 60
MICROMOLES_PER_MG_PER_DL = 88.4


def the_creatinine_giving(rate: float, patient: Dict[str, Any]) -> Optional[float]:
    """The creatinine that yields this filtration rate for this patient, in micromoles per litre.

    The equations run from the creatinine to the rate and not back, so the creatinine is found by
    halving the interval. Which equation applies is the corpus's own choice, by age.

    Args:
        rate: The filtration rate the report prints.
        patient: The patient, read for the age, sex and height the equations need.

    Returns:
        The creatinine, or `None` where no equation applies to this patient.
    """
    low, high = A_CREATININE_LIES_BETWEEN
    if _filtration_for(low, patient) is None or rate <= 0:
        return None
    for _ in range(SEARCHES):
        middle = (low + high) / 2
        found = _filtration_for(middle, patient)
        if found is None:
            return None
        low, high = (middle, high) if found > rate else (low, middle)
    return round((low + high) / 2, 1)


def _disagrees(reported: float, implied: Optional[float]) -> bool:
    """Whether a printed rate and the rate its creatinine implies are telling different stories."""
    if implied is None or reported <= 0:
        return False
    return abs(implied - reported) > reported * AGREES_WITHIN


def is_serum_creatinine(name: str, written: str) -> bool:
    """Whether this result is a serum creatinine, as opposed to a urine ratio that mentions one."""
    if A_URINE_RATIO.search(name):
        return False
    unit = written.lower()
    return any(named in unit for named in SERUM_UNITS) or not re.search(r"[a-z]", unit)


def in_milligrams_per_decilitre(written: str, figure: float) -> bool:
    """Whether a reported creatinine is in milligrams per decilitre rather than micromoles."""
    unit = written.lower()
    if "mg/dl" in unit:
        return True
    if any(named in unit for named in SERUM_UNITS[:2]):
        return False
    return figure < A_FIGURE_THIS_SMALL_IS_MG_PER_DL


def _in_the_unit_of(written: str, umol: float) -> str:
    """The creatinine written in whatever unit the report used.

    `_as_written` takes micromoles and does the conversion itself, so the figure is handed over in
    micromoles. Converting first divides by the same factor twice, which is how a creatinine of 550
    came to be written as 0.1 mg/dL.

    A toddler's creatinine is a quarter of a milligram per decilitre, and one decimal place cannot
    tell a quarter from a fifth: rounded to 0.2 it implies a filtration rate a quarter higher than
    the one printed beside it. Below a milligram the figure is written to two places, which is how
    a paediatric report writes it.
    """
    figure, unit = _figure_and_unit(written)
    in_milligrams = umol / MICROMOLES_PER_MG_PER_DL
    if figure is not None and in_milligrams_per_decilitre(written, float(figure)) \
            and in_milligrams < A_MILLIGRAM_PER_DECILITRE:
        return f"{in_milligrams:.2f} {unit}".strip()
    return _as_written(written, umol)


def _panels_of(encounter: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each panel reporting both a filtration rate and a creatinine, as (the rate, the creatinine)."""
    found = []
    for panel in encounter.get("lab_results") or []:
        metrics = panel.get("metrics") or []
        rate = next((item for item in metrics
                     if A_FILTRATION_RATE.match(str(item.get("name") or "")) and _value_of(item) is not None), None)
        creatinine = next((item for item in metrics
                           if CREATININE.search(str(item.get("name") or ""))
                           and _value_of(item) is not None
                           and is_serum_creatinine(str(item.get("name") or ""),
                                                   str(item.get("observed_value") or ""))), None)
        if rate is not None and creatinine is not None:
            found.append((rate, creatinine))
    return found


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Make every creatinine give the rate printed beside it, in place.

    Args:
        patient: The patient, read for the age, sex and height the equations need.
        encounters: Their whole record, rewritten in place.

    Returns:
        How many creatinines were recomputed.
    """
    recomputed = 0
    for encounter in encounters:
        restated = []
        for rate, creatinine in _panels_of(encounter):
            reported, was = _value_of(rate), str(creatinine.get("observed_value") or "")
            figure, _ = _figure_and_unit(was)
            charted = _value_of(creatinine)
            umol = the_creatinine_giving(reported, patient)
            if figure is None or charted is None or umol is None:
                continue
            in_micromoles = (charted * MICROMOLES_PER_MG_PER_DL
                             if in_milligrams_per_decilitre(was, charted) else charted)
            implied = _filtration_for(in_micromoles, patient)
            if not _disagrees(reported, implied):
                continue
            now = _in_the_unit_of(was, umol)
            creatinine["observed_value"] = now
            restated.append(Restated(("creatinine",), _figure_and_unit(now)[1], figure, _figure_and_unit(now)[0]))
            recomputed += 1
        if restated:
            _restate_throughout(encounter, restated)
            _restate_the_timeline(patient, encounter, restated)
    return recomputed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's creatinines."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    readings = people = 0
    for patient in patients:
        found = settled(patient, emr.get(patient["mrn_no"]) or [])
        readings += found
        people += bool(found)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return {"creatinines recomputed": readings, "patients": people}


def main() -> None:
    """Make every creatinine agree with the rate printed beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
