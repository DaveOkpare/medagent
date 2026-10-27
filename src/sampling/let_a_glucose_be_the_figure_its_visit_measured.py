"""Give every glucose recorded as a description the figure its own visit measured.

Twenty-one blood glucose panels hold no result. They hold a description of one: `severely elevated
(>400-600 mg/dL)`, the same twenty words in twenty-one hyperglycaemic emergencies, with a range of
`3.9-7.8 mmol/L` printed beside it. A reader cannot tell a glucose of 540 from one of 891, the
viewer cannot colour it, and `outside_range` reads the first number it finds -- the 400 inside the
description -- and calls the panel abnormal for the wrong reason.

Every one of them is recoverable from its own visit. Nineteen sit in a chart that measured the
glucose in another panel of the same admission: a comprehensive metabolic panel, a serum chemistry,
a point-of-care capillary reading. One more states it in its own objective -- PT000406's `Capillary
glucose point-of-care 642 mg/dL`. Nothing is carried in from another visit and nothing is invented.

The last has neither, and is a different fault wearing the same words. PT000049's schistosomiasis
admission carries a random glucose panel with no indication, no figure and no mention anywhere in
the note, asserting a hyperglycaemic emergency in a record about a worm. He is diabetic, and his
own random glucose panel reads 5.4 mmol/L at the two other visits that run one, so that is what
this one is given.

A result in milligrams per decilitre is then judged against a range in milligrams per decilitre:
`70-140 mg/dL`, which this corpus prints for thirty-five of its own random glucoses. Six panels
already held a figure in milligrams against the millimole range and are given the same, including
the two children whose hypoglycaemia of 45 and 48 mg/dL was being read against a millimole band.

Seven results also carried a severity word in brackets -- `(hypoglycaemia)`, `(elevated)`,
`(normal)`, `(high)`. A result states what was measured and the flag beside it states the
severity, so the word is dropped rather than left to disagree with either. One of the seven was
hiding behind it: PT000364's urine dipstick read `Positive (high)` for glucose in a hyperosmolar
hyperglycaemic admission and was flagged normal, because the bracket made the answer unreadable to
every pass that flags one.

Usage:
    python src/sampling/let_a_glucose_be_the_figure_its_visit_measured.py [--dry-run]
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
from data.lab_values import outside_range
from sampling.let_each_result_be_flagged_by_its_own_range import the_answer_found_something

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# The range this corpus prints for a random blood glucose in milligrams per decilitre.
A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST = "70-140 mg/dL"
# And in millimoles per litre, which is the range these panels already carry.
A_RANDOM_GLUCOSE_IN_MILLIMOLES_IS_JUDGED_AGAINST = "3.9-7.8 mmol/L"
# A severity word in brackets after a result, which the abnormal flag beside it already states.
A_SEVERITY_IN_BRACKETS = re.compile(
    r"\s*\((?:hypoglyc[ae]mia|hyperglyc[ae]mia|elevated|raised|low|high|normal)\)\s*$", re.I)


class AsTheVisitMeasuredIt(NamedTuple):
    """One glucose recorded as a description, and the figure its own visit measured.

    `measured_by` names where in that visit the figure is read from, so a reader can check it.
    """

    mrn: str
    at: int
    instead: str
    judged_against: str
    measured_by: str


AS_THE_VISIT_MEASURED_IT: Dict[str, Tuple[AsTheVisitMeasuredIt, ...]] = {
    "train": (
        AsTheVisitMeasuredIt("PT000031", 10, "810 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Comprehensive Metabolic Panel"),
        AsTheVisitMeasuredIt("PT000049", 17, "5.4 mmol/L",
                             A_RANDOM_GLUCOSE_IN_MILLIMOLES_IS_JUDGED_AGAINST,
                             "his own random glucose panel at two other visits"),
        AsTheVisitMeasuredIt("PT000057", 11, "550 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Serum Chemistry Panel"),
        AsTheVisitMeasuredIt("PT000093", 9, "891 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its point-of-care and renal panels, which agree"),
        AsTheVisitMeasuredIt("PT000117", 11, "580 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000182", 12, "580 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000195", 10, "620 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000199", 10, "550 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Comprehensive Metabolic Panel"),
        AsTheVisitMeasuredIt("PT000200", 11, "560 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000211", 10, "620 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000240", 10, "837 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Serum Chemistry Panel"),
        AsTheVisitMeasuredIt("PT000250", 11, "837 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000250", 13, "150 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Fasting Blood Glucose panel, at a routine review"),
        AsTheVisitMeasuredIt("PT000283", 10, "675 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000354", 10, "560 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Comprehensive Metabolic Panel"),
        AsTheVisitMeasuredIt("PT000364", 11, "620 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Comprehensive Metabolic Panel"),
        AsTheVisitMeasuredIt("PT000369", 13, "540 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000406", 11, "639 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000406", 17, "642 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "the capillary point-of-care reading in its own objective"),
        AsTheVisitMeasuredIt("PT000437", 13, "540 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Electrolytes and Renal Function panel"),
        AsTheVisitMeasuredIt("PT000457", 12, "652 mg/dL",
                             A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
                             "its Serum Chemistry Panel"),
    ),
    "eval": (),
}


def is_a_glucose(metric: Dict[str, Any]) -> bool:
    """Whether a reading measures a blood glucose."""
    return "glucos" in str(metric.get("name") or "").lower()


def describes_a_glucose_rather_than_stating_one(metric: Dict[str, Any]) -> bool:
    """Whether a result describes the glucose instead of giving the figure measured."""
    return "severely elevated" in str(metric.get("observed_value") or "").lower()


def the_unit_of(written: str) -> Optional[str]:
    """The unit a glucose is written in, or `None` when it carries none."""
    found = re.search(r"(mg/dL|mmol/L)", written, re.I)
    return found.group(1) if found else None


def _reflagged(metric: Dict[str, Any]) -> None:
    """Read one result against the range now beside it, as a figure or as a plain answer.

    A urine glucose answers yes or no rather than with a figure, and `the_answer_found_something`
    is the reading the standardising sweep makes of one.
    """
    read = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if read is None:
        read = the_answer_found_something(metric.get("observed_value"),
                                         metric.get("reference_range"))
    if read is not None:
        metric["is_abnormal"] = read


def the_severity_word_dropped(metric: Dict[str, Any]) -> bool:
    """Drop a severity word in brackets after a result, in place.

    Args:
        metric: One reading, as recorded. Modified in place.

    Returns:
        Whether anything needed it.
    """
    written = str(metric.get("observed_value") or "")
    plain = A_SEVERITY_IN_BRACKETS.sub("", written)
    if plain == written:
        return False
    metric["observed_value"] = plain
    _reflagged(metric)
    return True


def the_milligram_glucose_judged_in_milligrams(metric: Dict[str, Any]) -> bool:
    """Judge a glucose in milligrams per decilitre against a range in the same unit, in place.

    Args:
        metric: One glucose reading, as recorded. Modified in place.

    Returns:
        Whether anything needed it.
    """
    if the_unit_of(str(metric.get("observed_value") or "")) != "mg/dL":
        return False
    if the_unit_of(str(metric.get("reference_range") or "")) != "mmol/L":
        return False
    metric["reference_range"] = A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST
    _reflagged(metric)
    return True


def the_flag_its_range_denies_corrected(metric: Dict[str, Any]) -> bool:
    """Set one glucose's flag from the range printed beside it, in place.

    A result this pass has just made readable is read for the first time here: PT000364's urine
    glucose answered `Positive (high)` against `Negative` and was flagged normal, and no pass that
    flags a result could see the answer through the bracket.

    Args:
        metric: One glucose reading, as recorded. Modified in place.

    Returns:
        Whether the flag needed it.
    """
    was = bool(metric.get("is_abnormal"))
    _reflagged(metric)
    return bool(metric.get("is_abnormal")) != was


def _the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by the index it is numbered with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def _the_glucoses_of(event: Dict[str, Any]):
    """Every blood glucose reading in one visit, across all of its panels."""
    for panel in event.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if is_a_glucose(metric):
                yield metric


def _as_the_visit_measured_it(emr: Dict[str, Any], roster, tally: Dict[str, int]) -> None:
    """Give each described glucose the figure its own visit measured."""
    for row in roster:
        event = _the_visit_at(emr.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"{row.mrn} has no visit {row.at}"
            raise ValueError(msg)
        for metric in _the_glucoses_of(event):
            if not describes_a_glucose_rather_than_stating_one(metric):
                continue
            metric["observed_value"] = row.instead
            metric["reference_range"] = row.judged_against
            _reflagged(metric)
            tally["a glucose given the figure its visit measured"] = (
                tally.get("a glucose given the figure its visit measured", 0) + 1)


def _every_glucose_settled(emr: Dict[str, Any], tally: Dict[str, int]) -> None:
    """Settle every glucose's notation, whichever visit it was drawn at."""
    for events in emr.values():
        for event in events:
            for metric in _the_glucoses_of(event):
                if the_severity_word_dropped(metric):
                    tally["a severity word dropped from a result"] = (
                        tally.get("a severity word dropped from a result", 0) + 1)
                if the_milligram_glucose_judged_in_milligrams(metric):
                    tally["a glucose judged against a range in its own unit"] = (
                        tally.get("a glucose judged against a range in its own unit", 0) + 1)
                if the_flag_its_range_denies_corrected(metric):
                    tally["a glucose whose flag its own range denies"] = (
                        tally.get("a glucose whose flag its own range denies", 0) + 1)


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's glucoses, counting what each repair put right."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Dict[str, int] = {}
    _as_the_visit_measured_it(emr, AS_THE_VISIT_MEASURED_IT[cohort], tally)
    _every_glucose_settled(emr, tally)
    if not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Give every glucose recorded as a description the figure its own visit measured."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
