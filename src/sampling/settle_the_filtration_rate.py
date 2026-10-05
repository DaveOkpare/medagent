"""
Brings a filtration rate no analyser could report back to the creatinine beside it.

Fifty-nine reports state a filtration rate above anything a laboratory writes, and some of them are
not close: 7790, 9089, 10906 mL/min/1.73m2 against a creatinine of 0.4 mg/dL. The cause is the unit.
A creatinine written bare, as `0.4`, is milligrams per decilitre, and read as micromoles per litre it
describes a kidney filtering a hundred times faster than any kidney does. The conversion itself was
corrected where the sweeps recomputed a rate, but a rate no sweep had reason to touch kept the figure
it was first written with.

A rate is arithmetic on the creatinine, the age and the sex, so where a report states one no analyser
could and a creatinine sits beside it, the rate is computed again from that creatinine. Where the
report states no creatinine to compute from, the rate is brought to the highest figure a report
states, which is how a laboratory writes a filtration rate that is simply normal.

Usage:
    python src/sampling/settle_the_filtration_rate.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import filtration_rate
from sampling.hold_the_kidney_on_its_level import (
    CREATININE,
    THE_HIGHEST_RATE_REPORTED,
    _as_umol,
)
from sampling.redraw_the_shared_panel import (
    Restated,
    _figure_and_unit,
    _restate_the_timeline,
    _restate_throughout,
    _rewritten,
    _value_of,
    restate_the_pilot_extract,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

A_FILTRATION_RATE = re.compile(r"^(?:egfr|estimated glomerular filtration rate)$", re.I)
# How a note refers to a filtration rate, for restating a figure written in words.
AS_A_NOTE_WRITES_IT = ("egfr", "filtration rate", "gfr")


def beyond_what_a_report_states(metric: Dict[str, Any]) -> bool:
    """Whether a filtration rate is higher than any analyser reports."""
    standing = _value_of(metric)
    return standing is not None and standing > THE_HIGHEST_RATE_REPORTED


def the_rate_for(panel: Dict[str, Any], patient: Dict[str, Any]) -> float:
    """The rate this report's own creatinine gives, or the highest a report states.

    Args:
        panel: The report, read for the creatinine the rate follows from.
        patient: The patient, read for the age and sex the rate needs.

    Returns:
        The rate, never above the highest figure a report states.
    """
    creatinine = next((metric for metric in panel.get("metrics") or []
                       if CREATININE.search(str(metric.get("name") or ""))
                       and _value_of(metric) is not None), None)
    if creatinine is None:
        return THE_HIGHEST_RATE_REPORTED
    standing = _as_umol(str(creatinine.get("observed_value") or ""), _value_of(creatinine))
    wanted = filtration_rate(standing, float(patient.get("age") or 0.0),
                             str(patient.get("sex") or ""))
    return min(wanted if wanted is not None else THE_HIGHEST_RATE_REPORTED,
               THE_HIGHEST_RATE_REPORTED)


def settled(patient: Dict[str, Any],
            events: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Recompute every filtration rate no analyser could report, in place.

    Args:
        patient: The patient, read for the age and sex.
        events: The patient's encounters, corrected in place.

    Returns:
        The encounter and the figures that changed in it.
    """
    changed = []
    for event in events:
        restatements = _settled_in(event, patient)
        if restatements:
            changed.append((event, restatements))
    return changed


def _settled_in(event: Dict[str, Any], patient: Dict[str, Any]) -> List[Restated]:
    """Recompute one visit's impossible filtration rates, in place."""
    restatements: List[Restated] = []
    for panel in event.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if not A_FILTRATION_RATE.match(str(metric.get("name") or "").strip()):
                continue
            if not beyond_what_a_report_states(metric):
                continue
            was, unit = _figure_and_unit(str(metric.get("observed_value")))
            metric["observed_value"] = _rewritten(metric, the_rate_for(panel, patient))
            now, _ = _figure_and_unit(str(metric["observed_value"]))
            if now != was:
                named = (str(metric.get("name") or "").strip().lower(),)
                restatements.append(Restated(AS_A_NOTE_WRITES_IT + named, unit, was, now))
    return restatements


def settle_cohort(cohort: str, dry_run: bool) -> Dict[Tuple[str, int], List[Restated]]:
    """Recompute every impossible filtration rate in one cohort.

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
        for event, restatements in settled(patient, emr.get(patient["mrn_no"]) or []):
            changed[(patient["mrn_no"], event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def main() -> None:
    """Brings a filtration rate no analyser could report back to the creatinine beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        changed = settle_cohort(cohort, arguments.dry_run)
        figures = sum(len(restatements) for restatements in changed.values())
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {figures} rates settled across {len(changed)} visits, {len(patients)} patients")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
