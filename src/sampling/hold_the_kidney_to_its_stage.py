"""
Stops a kidney getting better after the record has staged its disease.

Chronic kidney disease is defined by months of reduced filtration, and it does not reverse. Twenty-
four records code a stage and then report a working kidney: a filtration rate of 8 and later one of
105, of 20 and later 110, of 12 and later 120. No kidney does that without a transplant, and none of
these records holds one.

The record's own diagnosis says what the figures have to support. A visit coding stage 3 is saying
the rate is between 30 and 59, stage 4 that it is between 15 and 29, stage 5 that it is under 15.
From that visit onwards the creatinine may not fall below the one that stage allows, which is a
different figure for every patient because the rate is computed from their age and sex as well. So
the floor is found by asking what creatinine gives this patient the best rate their stage permits,
and any later reading above that rate is brought down to it.

A dip before the staging visit is left alone. An acute injury on top of chronic disease really does
fall and recover, and the record is only held from the point where it commits to a stage.

The filtration rate beside a corrected creatinine is recomputed from it, every place the note states
the figure in words is restated, and the stage-5 pass that holds a failed kidney at its own observed
level runs after this one, so the worse finding wins where a record carries both.

Usage:
    python src/sampling/hold_the_kidney_to_its_stage.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import filtration_rate
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.hold_the_kidney_on_its_level import (
    A_FILTRATION_RATE,
    CREATININE,
    THE_HIGHEST_RATE_REPORTED,
    TRANSPLANTED,
    _as_umol,
    _as_written,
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

# A coded stage, however the record words it. Only 3, 4 and 5 say anything about the rate: stages 1
# and 2 are defined by damage with a rate that is still normal or nearly so.
A_CODED_STAGE = re.compile(r"(?:CKD|chronic kidney disease)[^.;]{0,40}stage\s*([345])"
                           r"|stage\s*([345])[^.;]{0,40}chronic kidney", re.I)
# The best filtration rate each stage allows. A record coding the stage is asserting this ceiling.
THE_BEST_RATE_EACH_STAGE_ALLOWS = {3: 59.0, 4: 29.0, 5: 14.0}
# How far below its ceiling a corrected reading is placed, so a record does not read as a flat line
# at exactly the ceiling.
BELOW_THE_CEILING = (0.80, 0.99)
STEPS = 32
# How far above the floor a run of readings is spread, so serial measurements do not read as one
# figure repeated. Upward only, because the floor is already the best the stage allows.
SPREAD_ABOVE_THE_FLOOR = 0.08
# The range a creatinine is searched over, in umol/L, and how finely.
CREATININE_RANGE = (40.0, 2000.0)
SEARCHES = 40
# How a note refers to a creatinine, for restating a figure written in words.
AS_A_NOTE_WRITES_IT = ("creatinine",)


def coded_stage(event: Dict[str, Any]) -> Optional[int]:
    """The chronic stage this visit codes, or `None` where it codes none.

    Args:
        event: One encounter.

    Returns:
        3, 4 or 5, or `None`.
    """
    named = " ; ".join(str(diagnosis.get("name") or "")
                       for diagnosis in event["metadata"].get("diagnoses") or [])
    found = A_CODED_STAGE.search(named)
    if not found:
        return None
    return int(found.group(1) or found.group(2))


def the_worst_stage_reached_by(events: List[Dict[str, Any]]) -> Dict[int, Optional[int]]:
    """The worst stage the record has committed to at or before each visit.

    A kidney cannot get better than a stage it has reached, which is what this pass holds. It can
    get worse, and almost every chronic record does: a visit coding stage 3 two years ago and one
    coding stage 5 last month is a kidney that declined, not a kidney that was always in failure.
    Holding every visit to the worst stage coded anywhere in the record said the second thing. It
    erased progression from the corpus -- and it pushed one patient's pre-pregnancy creatinine from
    215 to 450 umol/L, putting her in failure before the pregnancy that caused it.

    So each visit is held to the worst stage reached by then, and nothing earlier is judged by what
    a later visit found.

    Args:
        events: The patient's encounters.

    Returns:
        The stage each encounter is held to, by its identity; `None` where nothing has staged it yet.
    """
    oldest_first = sorted(events, key=lambda event: -(days_ago(
        str(event["metadata"].get("date_offset") or "")) or 0.0))
    reached: Optional[int] = None
    held: Dict[int, Optional[int]] = {}
    for event in oldest_first:
        stage = coded_stage(event)
        if stage is not None:
            reached = stage if reached is None else max(reached, stage)
        held[id(event)] = reached
    return held


def the_creatinine_for(rate: float, patient: Dict[str, Any]) -> Optional[float]:
    """The creatinine that gives this patient that filtration rate, in umol/L.

    The rate is computed from the creatinine, the age and the sex, so there is no formula the other
    way about; it is found by searching, which is exact enough at the precision a report is written
    to.

    Args:
        rate: The filtration rate wanted.
        patient: The patient, read for the age and sex.

    Returns:
        The creatinine, or `None` where the rate cannot be computed for this patient.
    """
    age, sex = float(patient.get("age") or 0.0), str(patient.get("sex") or "")
    if filtration_rate(CREATININE_RANGE[0], age, sex) is None:
        return None
    low, high = CREATININE_RANGE
    for _ in range(SEARCHES):
        middle = (low + high) / 2
        if (filtration_rate(middle, age, sex) or 0.0) > rate:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _where_below(key: str) -> float:
    """How far below its ceiling a corrected reading is placed, drawn from the record number."""
    low, high = BELOW_THE_CEILING
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:10], 16)
    return low + (high - low) * (digest % (STEPS + 1)) / STEPS


def _creatinines_in(event: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every creatinine the visit reports, with the panel it sits in."""
    return [(panel, metric) for panel in event.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if CREATININE.search(str(metric.get("name") or "")) and _value_of(metric) is not None]


def _too_good_for(stage: int, creatinine: float, patient: Dict[str, Any]) -> bool:
    """Whether a creatinine gives a better filtration rate than the stage allows."""
    rate = filtration_rate(creatinine, float(patient.get("age") or 0.0),
                           str(patient.get("sex") or ""))
    return rate is not None and rate > THE_BEST_RATE_EACH_STAGE_ALLOWS[stage]


def held(patient: Dict[str, Any],
         events: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Hold every reading after the staging visit to the stage the record codes, in place.

    Args:
        patient: The patient, read for the age and sex the rate is computed from.
        events: The patient's encounters, corrected in place.

    Returns:
        The encounter and the figures that changed in it.
    """
    if TRANSPLANTED.search(json.dumps(events, ensure_ascii=False)):
        return []
    reached = the_worst_stage_reached_by(events)
    changed = []
    for event in events:
        # A visit before anything was staged is left alone: a dip there is an acute injury.
        stage = reached.get(id(event))
        if stage is None:
            continue
        floor = the_creatinine_for(THE_BEST_RATE_EACH_STAGE_ALLOWS[stage]
                                   * _where_below(str(patient.get("mrn_no"))), patient)
        if floor is None:
            continue
        restatements = _held_in(event, stage, floor, patient)
        if restatements:
            changed.append((event, restatements))
    return changed


def _held_in(event: Dict[str, Any], stage: int, floor: float,
             patient: Dict[str, Any]) -> List[Restated]:
    """Hold one visit's creatinines to the staged level, and move the rate with them, in place.

    Each offending reading is placed just above the floor, spread a little so a run of them does not
    read as a flat line. Carrying the visit up by one multiplier was tried first and does not work:
    scaling a reading of 53 by what suits a reading of 106 leaves it at 87, which is still a better
    kidney than the stage allows. The shape those runs had was not worth keeping either -- a visit
    reporting a creatinine of 106 and one of 53 on the same day is a contradiction whatever the
    staging says.

    Args:
        event: The encounter, corrected in place.
        stage: The worst stage the record codes.
        floor: The creatinine that stage allows, in umol/L.
        patient: The patient, read for the age and sex the rate is computed from.

    Returns:
        What changed.
    """
    restatements: List[Restated] = []
    touched = []
    for position, (panel, metric) in enumerate(_creatinines_in(event)):
        written = str(metric.get("observed_value") or "")
        standing = _as_umol(written, _value_of(metric))
        if not _too_good_for(stage, standing, patient):
            continue
        was, unit = _figure_and_unit(written)
        metric["observed_value"] = _as_written(
            written, floor * (1.0 + SPREAD_ABOVE_THE_FLOOR * _where_below(f"{written}|{position}")))
        metric["is_abnormal"] = True
        now, _ = _figure_and_unit(str(metric["observed_value"]))
        if now == was:
            continue
        named = (str(metric.get("name") or "").strip().lower(),)
        restatements.append(Restated(AS_A_NOTE_WRITES_IT + named, unit, was, now))
        touched.append((panel, metric))
    for panel, metric in touched:
        restatements += _the_rate_beside(panel, metric, patient)
    return restatements + _rates_held_to(event, stage, patient)


def _the_rate_beside(panel: Dict[str, Any], creatinine: Dict[str, Any],
                     patient: Dict[str, Any]) -> List[Restated]:
    """Recompute the filtration rate in one panel from the creatinine beside it, in place.

    The rate is computed here rather than through the panel's derivation table, because that table
    is keyed on the panel's canonical name and several of these reports are not named canonically --
    which is how a creatinine of 2.0 mg/dL was left beside a rate of 65.

    Args:
        panel: The report, corrected in place.
        creatinine: The creatinine the rate must follow.
        patient: The patient, read for the age and sex.

    Returns:
        What changed.
    """
    standing = _as_umol(str(creatinine.get("observed_value") or ""), _value_of(creatinine))
    wanted = filtration_rate(standing, float(patient.get("age") or 0.0),
                             str(patient.get("sex") or ""))
    if wanted is None:
        return []
    changed = []
    for metric in panel.get("metrics") or []:
        if not A_FILTRATION_RATE.match(str(metric.get("name") or "").strip()):
            continue
        was, unit = _figure_and_unit(str(metric.get("observed_value")))
        metric["observed_value"] = _rewritten(metric, min(wanted, THE_HIGHEST_RATE_REPORTED))
        now, _ = _figure_and_unit(str(metric["observed_value"]))
        if now != was:
            changed.append(Restated(("egfr", "filtration rate"), unit, was, now))
    return changed


def _rates_held_to(event: Dict[str, Any], stage: int,
                   patient: Dict[str, Any]) -> List[Restated]:
    """Hold every filtration rate in a staged visit to what the stage allows, in place.

    A rate is only recomputed above where its own creatinine changed, so a visit could keep a stated
    rate of 38 beside a creatinine that puts it at 26 -- the figure was never wrong enough to be
    touched and never right either. Any rate better than the stage allows is taken from the
    creatinine beside it, or brought to the stage's own ceiling where the panel reports none.

    Args:
        event: The encounter, corrected in place.
        stage: The worst stage the record codes.
        patient: The patient, read for the age and sex.

    Returns:
        What changed.
    """
    allowed = THE_BEST_RATE_EACH_STAGE_ALLOWS[stage]
    changed = []
    for panel in event.get("lab_results") or []:
        creatinine = next((metric for metric in panel.get("metrics") or []
                           if CREATININE.search(str(metric.get("name") or ""))
                           and _value_of(metric) is not None), None)
        for metric in panel.get("metrics") or []:
            if not A_FILTRATION_RATE.match(str(metric.get("name") or "").strip()):
                continue
            standing = _value_of(metric)
            if standing is None or standing <= min(allowed, THE_HIGHEST_RATE_REPORTED):
                continue
            was, unit = _figure_and_unit(str(metric.get("observed_value")))
            metric["observed_value"] = _rewritten(metric, _the_rate_for(creatinine, allowed, patient))
            now, _ = _figure_and_unit(str(metric["observed_value"]))
            if now != was:
                changed.append(Restated(("egfr", "filtration rate"), unit, was, now))
    return changed


def _the_rate_for(creatinine: Optional[Dict[str, Any]], allowed: float,
                  patient: Dict[str, Any]) -> float:
    """The rate a panel should report: the one its creatinine gives, held to what the stage allows."""
    if creatinine is None:
        return allowed
    standing = _as_umol(str(creatinine.get("observed_value") or ""), _value_of(creatinine))
    wanted = filtration_rate(standing, float(patient.get("age") or 0.0),
                             str(patient.get("sex") or ""))
    return min(wanted if wanted is not None else allowed, allowed)


def hold_cohort(cohort: str, dry_run: bool) -> Dict[Tuple[str, int], List[Restated]]:
    """Hold every staged kidney in one cohort to its stage.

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
        for event, restatements in held(patient, emr.get(patient["mrn_no"]) or []):
            changed[(patient["mrn_no"], event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def main() -> None:
    """Stops a kidney getting better after the record has staged its disease."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        changed = hold_cohort(cohort, arguments.dry_run)
        figures = sum(len(restatements) for restatements in changed.values())
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {figures} figures held across {len(changed)} visits, {len(patients)} patients")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
