"""
Stops a chronic kidney disease getting better between one visit and the next.

Chronic kidney disease is scarring. It is defined by months of reduced filtration, and scarring does
not unscar: a patient filtering at 26 does not filter at 45 a year later. Thirty-eight patients do.
PT000051 runs 43, 30, 26, 43, 43, 28, 26, 42, 45, 27, 7 -- a kidney recovering and failing by turns
across five years, which is not how kidneys behave.

An acute injury on top of chronic disease is the exception the record itself records, and it is
real: a dehydration or an obstruction drops the filtration further and relieving it brings the
patient back to where they were. So a visit that codes an injury may dip, and what follows may climb
back -- but only back, never past, the level the chronic disease had already reached.

What the record states in words follows the figure, and so does the creatinine beside it, because
the two are one measurement reported twice.

Usage:
    python src/sampling/hold_the_failing_kidney_to_its_course.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.hold_the_kidney_on_its_level import (
    A_FILTRATION_RATE,
    CREATININE,
    _as_written,
    _value_of,
)
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

A_CHRONIC_KIDNEY = re.compile(r"chronic kidney disease|\bckd\b|chronic renal (?:failure|disease)", re.I)
# What the record says when it means the fall is temporary and will come back.
AN_INJURY_ON_TOP = re.compile(r"acute kidney injury|\baki\b|dehydration|obstruct|pre-?renal|"
                              r"hypovolaem|hypovolem|rhabdomyolysis|sepsis", re.I)
# No drift upward at all. A laboratory does vary, but a reading even slightly above the level the
# kidney reached can cross a stage boundary -- 30 against a stage-4 ceiling of 29 -- and then the
# record contradicts its own coding over a rounding error.
DRIFTS_BY_AT_MOST = 1.0
# Below this a kidney is failing rather than merely impaired, and nothing brings it back.
A_FAILING_KIDNEY_FILTERS_UNDER = 60.0
# A record that has measured a failing kidney in a patient whose chronic list carries the disease has
# established that the kidney is impaired, whichever visit happened to measure it. An acute injury
# explains a reading below the level the chronic disease reached; nothing explains one back in the
# normal range afterwards, so this becomes the ceiling from the first failing reading onward.
A_FAILING_KIDNEY_NEVER_RETURNS_ABOVE = 59.0
# Below this the kidney has failed outright, and reaching it this many times is not bad luck.
A_FAILED_KIDNEY_FILTERS_UNDER = 15.0
FAILING_TWICE_IS_NOT_AN_INJURY = 2


class Visit(NamedTuple):
    """One visit's filtration readings, and what the record says around them."""

    days: float
    encounter: Dict[str, Any]
    rates: List[Dict[str, Any]]
    chronic: bool
    injured: bool

    @property
    def lowest(self) -> float:
        """The lowest filtration this visit reported, which is the level its day reached."""
        return min(rate for metric in self.rates if (rate := _value_of(metric)) is not None)

    def sets_the_level(self, has_failed_before: bool = False) -> bool:
        """Whether this visit's reading becomes the level the kidney cannot climb back past.

        A visit that codes the chronic disease without an acute injury on top does. A visit coded
        for something else reports the kidney in passing and may be measuring a dip; an injured one
        is measuring a dip by definition, and that dip passes.

        An injury is only an explanation the first time. A kidney that measures seven twice is not
        being injured twice to the same depth -- it has failed -- and once the record shows that,
        an injured visit sets the level like any other. Without this a record flips between seven
        and a hundred and twenty for years, calling each fall an acute injury.

        Args:
            has_failed_before: Whether the record already shows this kidney failing more than once.

        Returns:
            Whether the reading becomes the level.
        """
        return self.chronic and (has_failed_before or not self.injured)


def _visits_reporting_filtration(encounters: List[Dict[str, Any]], listed: str) -> List["Visit"]:
    """Every dated visit that reports a filtration rate, oldest first.

    Args:
        encounters: The patient's whole record.
        listed: The patient's chronic conditions, which say whether the disease is chronic at every
            visit and not only at the ones a clerk coded it on. A kidney does not stop being scarred
            because the visit was booked for something else.

    Returns:
        The visits, oldest first.
    """
    found = []
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        named = " ".join(item.get("name") or "" for item in metadata.get("diagnoses") or [])
        if days is None:
            continue
        # Every rate the visit reports, not the first: a ward round charts the same kidney nine
        # times, and correcting one of the nine leaves eight saying the opposite.
        rates = [metric for panel in encounter.get("lab_results") or []
                 for metric in panel.get("metrics") or []
                 if A_FILTRATION_RATE.match(str(metric.get("name") or ""))
                 and _value_of(metric) is not None]
        if rates:
            found.append(Visit(days, encounter, rates,
                               bool(A_CHRONIC_KIDNEY.search(named + " | " + listed)),
                               bool(AN_INJURY_ON_TOP.search(named))))
    # Two visits on one day have no chronology between them, so the lower reading goes first and
    # becomes the day's level. Leaving the order to chance let a pair straddle a stage boundary --
    # 15 at one and 14 at the other, the record calling the same kidney stage 4 and stage 5.
    return sorted(found, key=lambda visit: (-visit.days, visit.lowest))


def held(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Hold one record's filtration to a course a kidney can take, in place.

    Args:
        patient: The patient, read for the age and sex a creatinine is computed against.
        encounters: The patient's whole record, rewritten in place.

    Returns:
        How many readings were brought back.
    """
    listed = " | ".join(str(item) for item in patient.get("medical_conditions") or [])
    visits = _visits_reporting_filtration(encounters, listed)
    # Visits, not readings. An intensive-care admission charts the same injured kidney every
    # morning, so five low readings across five days of one admission are one episode of failure
    # and not five. Counting the readings made a single acute injury read as a kidney that had
    # failed repeatedly, which fixed its worst day as the level it could never climb back past --
    # and that is what held one patient at a dialysis-range creatinine for the three years after a
    # hypertensive emergency she had in fact recovered from.
    failures = sum(1 for visit in visits
                   if any((rate := _value_of(metric)) is not None
                          and rate < A_FAILED_KIDNEY_FILTERS_UNDER for metric in visit.rates))
    has_failed_before = failures >= FAILING_TWICE_IS_NOT_AN_INJURY
    chronic_by_list = bool(A_CHRONIC_KIDNEY.search(listed))
    settled, floor = 0, None
    for visit in visits:
        # The ceiling sticks: `floor` only ever falls, so once one visit has measured a failing
        # kidney every visit after it is held below the normal range too.
        if chronic_by_list and _measures_a_failing_kidney(visit):
            floor = min(floor or A_FAILING_KIDNEY_NEVER_RETURNS_ABOVE,
                        A_FAILING_KIDNEY_NEVER_RETURNS_ABOVE)
        # Every reading is judged on its own. An injury explains one below the level the chronic
        # disease reached -- and does not become the new level, because it passes -- but nothing
        # explains one above it, in the same visit or any other.
        above = []
        for metric in visit.rates:
            rate = _value_of(metric)
            if rate is None:
                continue
            if floor is not None and rate > _to_the_precision_of(metric, floor) * DRIFTS_BY_AT_MOST:
                above.append(metric)
            elif _sets_the_level(rate, visit, has_failed_before):
                floor = rate if floor is None else min(floor, rate)
        if not above or floor is None:
            continue
        restated = [_rewritten(metric, floor) for metric in above]
        restated += _creatinine_beside(visit.encounter, patient, floor)
        _restate_throughout(visit.encounter, [item for item in restated if item])
        _restate_the_timeline(patient, visit.encounter, [item for item in restated if item])
        settled += len(above)
    return settled


def _measures_a_failing_kidney(visit: Visit) -> bool:
    """Whether this visit measured a kidney that is no longer filtering normally."""
    return any(rate is not None and rate < A_FAILING_KIDNEY_FILTERS_UNDER
               for metric in visit.rates if (rate := _value_of(metric)) is not None)


def _sets_the_level(rate: float, visit: Visit, has_failed_before: bool) -> bool:
    """Whether one reading becomes the level the kidney cannot climb back past.

    A rate this low is kidney failure whoever coded the visit for: a patient filtering at seven has
    failed kidneys whether the clerk wrote hypertensive emergency, burns or nothing at all. Above
    that the visit has to be about the kidney before its reading means anything lasting.

    Args:
        rate: The filtration rate reported.
        visit: The visit reporting it.
        has_failed_before: Whether the record already shows this kidney failing more than once.

    Returns:
        Whether the reading becomes the level.
    """
    if rate < A_FAILED_KIDNEY_FILTERS_UNDER and has_failed_before:
        return True
    return visit.sets_the_level(has_failed_before) and rate < A_FAILING_KIDNEY_FILTERS_UNDER


def _to_the_precision_of(metric: Dict[str, Any], rate: float) -> float:
    """One rate as this report would print it.

    A reading is judged against the floor as the report can write it, not against the floor itself.
    A floor of 14.6 on a report that prints whole numbers is written 15, and comparing the 15 that
    comes back against the 14.6 it came from holds the same reading again on every sweep.

    Args:
        metric: The reading, read for how many decimals its report carries.
        rate: The rate.

    Returns:
        The rate rounded to that precision.
    """
    from sampling.redraw_the_shared_panel import _decimals_of

    return round(rate, _decimals_of(metric))


def _rewritten(metric: Dict[str, Any], rate: float) -> Optional[Any]:
    """Put a filtration rate back to the level the kidney had reached."""
    from sampling.redraw_the_shared_panel import Restated, _decimals_of, _figure_and_unit

    was = str(metric.get("observed_value") or "")
    figure, unit = _figure_and_unit(was)
    if figure is None:
        return None
    now = f"{rate:.{_decimals_of(metric)}f}"
    metric["observed_value"] = f"{now}{unit}" if unit.startswith((" ", "%")) or not unit else f"{now} {unit}"
    return Restated(("egfr", "filtration rate", "gfr"), unit, figure, now)


def _creatinine_beside(encounter: Dict[str, Any], patient: Dict[str, Any],
                       rate: float) -> List[Any]:
    """Bring the creatinine on the same report to the one that rate follows from."""
    from sampling.hold_the_kidney_to_its_stage import the_creatinine_for
    from sampling.redraw_the_shared_panel import Restated, _figure_and_unit

    restated = []
    for panel in encounter.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if not CREATININE.search(str(metric.get("name") or "")) or _value_of(metric) is None:
                continue
            was = str(metric.get("observed_value") or "")
            figure, _ = _figure_and_unit(was)
            if figure is None:
                continue
            wanted = the_creatinine_for(rate, patient)
            if wanted is None:
                continue
            now = _as_written(was, wanted)
            metric["observed_value"] = now
            figure_now, unit_now = _figure_and_unit(now)
            restated.append(Restated(("creatinine",), unit_now, figure, figure_now))
    return restated


def _cohort(cohort: str, dry_run: bool) -> Tuple[int, int]:
    """Settle one cohort, returning (readings held, patients)."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    readings = people = 0
    for patient in patients:
        settled = held(patient, emr.get(patient["mrn_no"]) or [])
        readings += settled
        people += bool(settled)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return readings, people


def main() -> None:
    """Hold every failing kidney to a course it could have taken."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for cohort in COHORT_FILES:
        readings, people = _cohort(cohort, arguments.dry_run)
        report[cohort] = {"readings held": readings, "patients": people}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
