"""
Stops a kidney that has failed for good coming back to normal.

Fifteen patients have a visit that records chronic end-stage kidney disease -- CKD stage 5, ESRD, a
dialysis schedule -- with a creatinine of 400 to 813 umol/L, and a later visit that reports 70 to 120.
Chronic kidney failure does not recover. An acute injury does, and most of the forty-five readings
that fall this way are exactly that: an obstruction relieved, a dehydration corrected, a tubular
necrosis resolving. Those are left alone. What cannot happen is the chronic kind getting better.

A later reading that has fallen to normal is lifted back onto the level that patient's own failed
kidney sits at, moved a little the way a chronic creatinine moves between visits with fluid and with
dialysis, and drawn reproducibly from the record number so two patients do not share a figure. The
unit the report was written in is the unit it keeps, and `standardize_emr` recomputes the filtration
rate from the new number afterwards.

A transplant does normalise a creatinine, so a record that mentions one is not read here.

Usage:
    python src/sampling/hold_the_kidney_on_its_level.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from data.derived_results import filtration_rate, recomputed
from data.lab_panels import in_canonical_unit, parameter_named
from data.lab_values import reading
from data.emr_refinement_seeds import canonical_panel
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

CREATININE = re.compile(r"creatinine", re.I)
# A laboratory names this assay a dozen ways, and the equation or the unit it appends is not
# part of the name: "eGFR (CKD-EPI)", "Estimated GFR (eGFR)" and "eGFR (mL/min/1.73m2)" are
# the same measurement. Anchoring the name to its end hid 234 readings from every kidney rule.
A_FILTRATION_RATE = re.compile(r"^(?:egfr|estimated\s+(?:glomerular\s+filtration\s+rate|gfr))\b", re.I)
LEADING_NUMBER = re.compile(r"^\s*(\d+(?:[.,]\d+)?)")
# Chronic, irreversible kidney failure. A transplant is left out: that is the one thing which does
# bring a creatinine back.
# Being on dialysis, not discussing it: a plan that says the patient "may need dialysis" or that
# dialysis "was explained" is a conversation about the future, not a failed kidney today.
FAILED_FOR_GOOD = re.compile(r"end.stage (?:renal|kidney)|\bESRD\b|\bESKD\b"
                             r"|CKD stage\s*5|stage\s*5 chronic"
                             # A note that spells the disease out instead of abbreviating it says the
                             # same thing, and uraemia is what stage 5 is called when it is felt.
                             r"|chronic kidney disease[^.]{0,30}stage\s*5"
                             r"|stage\s*5[^.]{0,30}chronic kidney"
                             r"|chronic kidney disease[^.]{0,40}(?:uraemia|uremia)"
                             r"|(?:on|established on|receiving|maintenance|thrice[\s\u2010-\u2015-]weekly"
                             r"|sessions? of)\s+(?:h(?:a)?emo)?dialysis"
                             r"|dialysis[\s\u2010-\u2015-]dependent"
                             r"|dialysis (?:three times|twice) (?:a |per )?week", re.I)
TRANSPLANTED = re.compile(r"transplant", re.I)
# A creatinine this high is failure rather than a bad day.
IN_FAILURE_UMOL = 400.0
# And this low is better than a failed kidney can manage. It is not the top of the normal range: a
# creatinine of 159 umol/L reads as a filtration rate around 45, which is moderate disease, and a
# kidney that has reached stage 5 cannot climb back to moderate any more than it can to normal. The
# figure is roughly where an adult's filtration rate crosses out of stage 5.
BETTER_THAN_FAILURE_ALLOWS_UMOL = 300.0
# How far a chronic creatinine moves between visits, as a share of the patient's own level.
STAYS_WITHIN = (0.80, 1.10)
STEPS = 24
# No equation turns a failure-level creatinine into a working kidney, or a normal one into a failed
# kidney. Where the two contradict each other in kind the disagreement is not a choice of equation --
# the corpus and this repository do not use the same one, and two equations differ by a third at the
# top of the range -- so only a contradiction of kind is corrected, and the rate is what moves,
# because the creatinine is measured and the rate is arithmetic on it.
A_WORKING_RATE = 30.0
A_NORMAL_CREATININE_UMOL = 120.0
# A filtration rate is reported no higher than this; above it a laboratory says ">90".
THE_HIGHEST_RATE_REPORTED = 120.0
# A micromole per litre is 1/88.4 of a milligram per decilitre.
UMOL_PER_MG = 88.4
# Some reports give the figure with no unit at all. A creatinine under this can only be milligrams per
# decilitre; above it, micromoles per litre.
BARE_FIGURE_IS_MG_BELOW = 20.0


def _is_mg(written: str, value: float) -> bool:
    """Whether a reading is in milligrams per decilitre, including where it names no unit."""
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    return "mg" in unit.lower() or (not unit and value < BARE_FIGURE_IS_MG_BELOW)


def _as_umol(written: str, value: float) -> float:
    """One creatinine in micromoles per litre, whichever unit the report wrote it in."""
    return value * UMOL_PER_MG if _is_mg(written, value) else value


def _as_written(written: str, umol: float) -> str:
    """One creatinine written back in the unit and shape the report used."""
    number = LEADING_NUMBER.match(written)
    value = float(number.group(1).replace(",", "")) if number else 0.0
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    if _is_mg(written, value):
        return f"{umol / UMOL_PER_MG:.1f} {unit}".strip()
    return f"{round(umol):g} {unit}".strip()


def _within_the_band(key: str) -> float:
    """Where in its band a value sits, reproducibly from the key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def readings(events: List[Dict[str, Any]]) -> List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]]:
    """Every creatinine in one patient's record, newest last.

    Args:
        events: The patient's encounters.

    Returns:
        (days ago, the value in umol/L, the encounter, the metric) for each reading.
    """
    found = []
    for event in events:
        when = days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0
        for panel in event.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                if not CREATININE.search(str(metric.get("name") or "")):
                    continue
                written = str(metric.get("observed_value") or "")
                number = LEADING_NUMBER.match(written)
                if not number:
                    continue
                found.append((when, _as_umol(written, float(number.group(1).replace(",", ""))),
                              event, metric))
    return sorted(found, key=lambda row: -row[0])


def the_failed_level(events: List[Dict[str, Any]]) -> Optional[Tuple[float, float]]:
    """When the kidney was first recorded as failed for good, and the creatinine it sat at.

    Args:
        events: The patient's encounters.

    Returns:
        (days ago, the creatinine in umol/L), or `None` where no visit records chronic failure.
    """
    for when, value, event, _ in readings(events):
        written = json.dumps(event, ensure_ascii=False)
        if value >= IN_FAILURE_UMOL and FAILED_FOR_GOOD.search(written) and not TRANSPLANTED.search(written):
            return when, value
    return None


def hold(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Lift every later normal creatinine back onto the level the failed kidney sits at, in place.

    Args:
        patient: The patient, read for the record number the draw is seeded from.
        events: The patient's encounters, corrected in place.

    Returns:
        How many readings were lifted.
    """
    failed = the_failed_level(events)
    if failed is None or TRANSPLANTED.search(json.dumps(events, ensure_ascii=False)):
        return 0
    failed_when, level = failed
    low, high = STAYS_WITHIN
    lifted = 0
    for (when, index), group in _by_visit(readings(events)).items():
        if when >= failed_when:
            continue
        key = f"{patient.get('mrn_no')}|{index}|{when}"
        held = level * (low + (high - low) * _within_the_band(key))
        floor = level * low
        moved = False
        # Where the visit opens below normal the whole series is carried up together, so a creatinine
        # falling across an admission still falls by the same steps. Where it opens in failure and
        # falls to normal inside the visit, only the readings that reach normal are floored, because
        # the fall itself is what cannot happen.
        climb = held / group[0][1] if group[0][1] and group[0][1] <= BETTER_THAN_FAILURE_ALLOWS_UMOL else None
        for _, value, event, metric in group:
            settled = value * climb if climb else (floor if value <= BETTER_THAN_FAILURE_ALLOWS_UMOL else None)
            if settled is None:
                continue
            metric["observed_value"] = _as_written(str(metric.get("observed_value") or ""), settled)
            metric["is_abnormal"] = True
            lifted += 1
            moved = True
        if moved:
            _restate_what_follows(patient, group)
    return lifted


def _restate_what_follows(patient: Dict[str, Any],
                          group: List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]]) -> None:
    """Recompute the filtration rate beside a creatinine that has just been lifted.

    An estimated filtration rate is arithmetic on the creatinine, so a lifted creatinine leaves it
    reading a healthy kidney's: 486 umol/L beside 92 mL/min. Only the panels touched here are
    recomputed, because a filtration rate that disagrees with an untouched creatinine is a question
    about which of the two is right rather than a sum to redo.

    Args:
        patient: The patient, read for the age and sex the rate needs.
        group: The readings just lifted, which name the panels they sit in.
    """
    for _, _, event, metric in group:
        for panel in event.get("lab_results") or []:
            if metric not in (panel.get("metrics") or []):
                continue
            named = canonical_panel(str(panel.get("panel_name") or ""))
            held: Dict[str, float] = {}
            for held_metric in panel.get("metrics") or []:
                parameter = parameter_named(held_metric.get("name"), named)
                value = reading(held_metric.get("observed_value"))
                if parameter and value is not None:
                    held.setdefault(parameter, in_canonical_unit(parameter, value,
                                                                 held_metric.get("observed_value")))
            wanted = recomputed(named, held, patient)
            for held_metric in panel.get("metrics") or []:
                parameter = parameter_named(held_metric.get("name"), named)
                settled = wanted.get(parameter) if parameter else None
                if settled:
                    held_metric.update({key: value for key, value in settled.items() if key != "name"})


def _by_visit(found: List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]]
              ) -> Dict[Tuple[float, int], List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]]]:
    """The readings grouped by the visit and day they were drawn on, each group in its own order."""
    grouped: Dict[Tuple[float, int], List[Any]] = {}
    for row in found:
        grouped.setdefault((row[0], int(row[2]["metadata"].get("event_index") or 0)), []).append(row)
    return grouped


def contradicts_in_kind(creatinine: float, rate: float) -> bool:
    """Whether a creatinine and the filtration rate beside it describe different kidneys.

    Args:
        creatinine: The creatinine in micromoles per litre.
        rate: The filtration rate as the report states it.

    Returns:
        Whether no choice of equation reconciles the two.
    """
    if creatinine >= IN_FAILURE_UMOL and rate > A_WORKING_RATE:
        return True
    return creatinine < A_NORMAL_CREATININE_UMOL and rate < A_WORKING_RATE


def settle_the_rate_against_its_creatinine(patient: Dict[str, Any],
                                           events: List[Dict[str, Any]]) -> int:
    """Recompute a filtration rate that describes a different kidney from its own creatinine.

    This runs after the lifting, so a creatinine already held at a failed level is the one the rate
    is taken from.

    Args:
        patient: The patient, read for the age and sex the rate needs.
        events: The patient's encounters, corrected in place.

    Returns:
        How many rates were recomputed.
    """
    settled = 0
    for event in events:
        for panel in event.get("lab_results") or []:
            creatinine = _the_creatinine_in(panel)
            metric = _the_rate_in(panel)
            if creatinine is None or metric is None:
                continue
            stated = _value_of(metric)
            if stated is None or not contradicts_in_kind(creatinine, stated):
                continue
            wanted = filtration_rate(creatinine, float(patient.get("age") or 0.0),
                                     str(patient.get("sex") or "F"))
            if wanted is None:
                continue
            written = str(metric.get("observed_value") or "")
            unit = LEADING_NUMBER.sub("", written, count=1).strip()
            metric["observed_value"] = f"{min(wanted, THE_HIGHEST_RATE_REPORTED):.0f} {unit}".strip()
            settled += 1
    return settled


def _value_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result opens with, or `None` when it records none."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return float(found.group(1).replace(",", "")) if found else None


def _the_creatinine_in(panel: Dict[str, Any]) -> Optional[float]:
    """The panel's creatinine in micromoles per litre, or `None` when it reports none."""
    for metric in panel.get("metrics") or []:
        if CREATININE.search(str(metric.get("name") or "")) and _value_of(metric) is not None:
            written = str(metric.get("observed_value") or "")
            return _as_umol(written, _value_of(metric))
    return None


def _the_rate_in(panel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The panel's filtration rate result, or `None` when it reports none."""
    return next((metric for metric in panel.get("metrics") or []
                 if A_FILTRATION_RATE.match(str(metric.get("name") or "").strip())
                 and _value_of(metric) is not None), None)


def hold_cohort(cohort: str, dry_run: bool) -> Counter:
    """Hold every chronically failed kidney in one cohort on its own level.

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
        events = emr.get(patient["mrn_no"]) or []
        lifted = hold(patient, events)
        lifted += settle_the_rate_against_its_creatinine(patient, events)
        if lifted:
            tally[patient["mrn_no"]] = lifted
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Stops a kidney that has failed for good coming back to normal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = hold_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} readings held across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
