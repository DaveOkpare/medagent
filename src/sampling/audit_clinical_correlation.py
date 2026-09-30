"""Do a visit's numbers hold together, and do they say what the visit says happened?

Three questions, none of which the other checks ask:

* Is each panel complete? A full blood count reporting three of fourteen parameters is three lines
  off an analyser printout, not a test a laboratory ran.
* Do a panel's own numbers agree with each other? A haematocrit that is not about three times the
  haemoglahin, or a differential that does not add to a hundred, is a panel assembled parameter by
  parameter rather than measured from one sample.
* Does the number match the illness? Only where the visit is making the diagnosis, because a treated
  hypothyroid patient has a normal thyroid result and that is the point of treating them, and only
  where the unit beside the number can be read, because the corpus records creatinine in both
  micromoles and milligrams per decilitre.

Usage:
    python src/sampling/audit_clinical_correlation.py
    python src/sampling/audit_clinical_correlation.py --examples 6
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.emr_refinement_seeds import canonical_panel
from data.clinical_text import as_name
from data.lab_panels import RELATIONSHIPS, in_canonical_unit, missing_from, parameter_named
from data.lab_values import outside_range, reading

DATA_DIR = ROOT / "data"
COHORTS: Dict[str, Tuple[str, str]] = {"train": ("patients.json", "emr.json"),
                                       "eval": ("patient_eval.json", "emr_eval.json")}
MAKING_THE_DIAGNOSIS = re.compile(r"^Acute|^Subacute", re.I)
# The parameter whose canonical unit a threshold is written in, so the conversions live in one place --
# `data.lab_panels.OTHER_UNITS` -- rather than once here and once there.
THRESHOLD_UNITS: Dict[str, str] = {"creatinine": "Creatinine", "glucose": "Glucose",
                                   "haemoglobin": "Haemoglobin"}
# A differential is reported as a share of the cells counted or as an absolute count, and a threshold
# written as a percentage means nothing against a count per litre.
PERCENT = "percent"
# A conversion standing for "judge this against the range the report prints beside it".
ABOVE_ITS_OWN_RANGE = "above its own range"
# (what the visit says, which measurement, which conversion, what the number has to be, how to say it).
# Only pairings where the diagnosis *is* the number: an anaemia is a low haemoglobin by definition.
EXPECTATIONS = (
    (r"\banaemia\b|\banemia\b", r"haemoglobin|hemoglobin|^hb$", "haemoglobin",
     lambda value: value < 12.0, "a low haemoglobin"),
    (r"hypokalaemia|hypokalemia", r"potassium", None, lambda value: value < 3.5, "a low potassium"),
    (r"hyperkalaemia|hyperkalemia", r"potassium", None, lambda value: value > 5.5, "a high potassium"),
    (r"hyponatraemia|hyponatremia", r"sodium", None, lambda value: value < 135, "a low sodium"),
    # A creatinine is read against the range printed beside it rather than one fixed number, because a
    # four-year-old's kidneys clear a smaller body: eighty-nine micromoles is a kidney injury in a
    # child and an ordinary result in an adult, and a threshold cannot be both.
    (r"acute kidney injury", r"creatinine", ABOVE_ITS_OWN_RANGE, None, "a raised creatinine"),
    (r"diabetic ketoacidosis", r"glucose", "glucose", lambda value: value > 13.9, "a high glucose"),
    (r"thrombocytopenia", r"platelet", None, lambda value: value < 150, "low platelets"),
    # Now that a panel reports its whole printout, a red-cell index can be read against the kind of
    # anaemia and a differential against the kind of infection. Each threshold is set where the number
    # would rule the diagnosis out, not where it becomes typical: an audit for contradictions that
    # reports atypical-but-possible records is worse than no audit, because the real faults get lost
    # among them. A neutrophil share of 45 per cent does not rule out a bacterial infection either --
    # a neutropenic sepsis, an early presentation and a viral co-infection all produce one -- so the
    # line sits below that, where the count stops being compatible with the diagnosis at all.
    (r"iron deficiency", r"mean cell volume|^mcv$", None, lambda value: value < 95,
     "a red cell volume iron deficiency could produce"),
    (r"(?:b12|b 12|folate|pernicious) ", r"mean cell volume|^mcv$", None, lambda value: value > 80,
     "a red cell volume a macrocytic anaemia could produce"),
    (r"bacterial pneumonia|\bsepsis\b|septic shock|cellulitis|pyelonephritis|bacterial meningitis",
     r"^neutrophils", PERCENT, lambda value: value > 35, "a neutrophil share a bacterial infection "
     "could produce"),
    (r"diabetic ketoacidosis", r"bicarbonate", None, lambda value: value < 18,
     "the acidosis the diagnosis is defined by"),
)
COMPILED = tuple((re.compile(said, re.I), re.compile(measure, re.I), conversion, holds, says)
                 for said, measure, conversion, holds, says in EXPECTATIONS)


def _in_threshold_unit(conversion: Optional[str], value: float, written: str) -> Optional[float]:
    """The value in the unit its threshold is written in, or `None` when the unit cannot be read.

    Args:
        conversion: A key in `THRESHOLD_UNITS`, `PERCENT`, or `None` when the measurement has one unit.
        value: The number as recorded.
        written: The result as recorded, unit and all.

    Returns:
        The converted value.
    """
    if conversion is None:
        return value
    if conversion == PERCENT:
        return value if "%" in written else None
    return in_canonical_unit(THRESHOLD_UNITS[conversion], value, written)


def _panels(event: Dict[str, Any]) -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    """Each of an encounter's laboratory reports, under the name it is recorded by."""
    for panel in event.get("lab_results") or []:
        yield canonical_panel(str(panel.get("panel_name") or "")), list(panel.get("metrics") or [])


def incomplete_panels(event: Dict[str, Any]) -> Iterator[Tuple[str, Tuple[str, ...]]]:
    """Every panel of this encounter that reports fewer parameters than the test has."""
    for panel, metrics in _panels(event):
        absent = missing_from(tuple(str(metric.get("name")) for metric in metrics), panel)
        if absent:
            yield panel, absent


# A count with blasts or band forms in it has a population the five mature lines do not cover, so they
# do not add to the whole on their own: a leukaemic count of 48 with 62 per cent blasts leaves 18 for
# the rest, and that is the report being right. A report naming one is left to a reader.
ANOTHER_CELL_LINE = re.compile(r"blast|band form|promyelo|metamyelo|myelocyte|atypical lymph", re.I)
DIFFERENTIAL_RULE = "differential"


def broken_relationships(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    """Every arithmetic fact that fails between a panel's own numbers."""
    for panel, metrics in _panels(event):
        for says in failing_relationships(panel, metrics):
            yield panel, says


def failing_relationships(panel: str, metrics: List[Dict[str, Any]]) -> Iterator[str]:
    """Every arithmetic fact one report's own numbers do not satisfy.

    Args:
        panel: The canonical panel name.
        metrics: The report's measurements as recorded.

    Yields:
        What each failing relationship says, in the words the rule states it in.
    """
    written = " ".join(str(metric.get("observed_value") or "") for metric in metrics)
    counted_apart = bool(ANOTHER_CELL_LINE.search(written))
    held: Dict[str, float] = {}
    for metric in metrics:
        named = parameter_named(metric.get("name"), panel)
        value = reading(metric.get("observed_value"))
        if named is not None and value is not None:
            held.setdefault(named, in_canonical_unit(named, value, metric.get("observed_value")))
    for relationship in RELATIONSHIPS.get(panel, ()):
        values = [held.get(parameter) for parameter in relationship.parameters]
        if any(value is None for value in values):
            continue
        if counted_apart and DIFFERENTIAL_RULE in relationship.says:
            continue
        if not relationship.holds(*values):
            yield relationship.says


def disagreeing_flags(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    """Every result whose abnormal flag contradicts the number and the range beside it."""
    for panel, metrics in _panels(event):
        for metric in metrics:
            abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
            if abnormal is not None and metric.get("is_abnormal") is not abnormal:
                yield panel, f"{metric.get('name')} = {metric.get('observed_value')} " \
                             f"(ref {metric.get('reference_range')}) flagged {metric.get('is_abnormal')}"


def _recorded_illness(event: Dict[str, Any]) -> str:
    """What this visit says the patient had, as one folded string."""
    meta = event["metadata"]
    return " ; ".join([as_name(meta.get("linked_condition"))]
                      + [as_name(entry.get("name")) for entry in meta.get("diagnoses") or []])


def contradicted_expectations(event: Dict[str, Any]) -> Iterator[str]:
    """Every diagnosis this visit makes that its own numbers do not support."""
    if not MAKING_THE_DIAGNOSIS.search(str(event["metadata"].get("acuity") or "")):
        return
    said = _recorded_illness(event)
    readings = [(as_name(metric.get("name")), reading(metric.get("observed_value")),
                 str(metric.get("observed_value") or ""), metric.get("reference_range"))
                for _, metrics in _panels(event) for metric in metrics]
    for diagnosis, measure, conversion, holds, says in COMPILED:
        if not diagnosis.search(said):
            continue
        if conversion == ABOVE_ITS_OWN_RANGE:
            judged = [(written, outside_range(written, printed)) for name, _, written, printed in readings
                      if measure.search(name)]
            flagged = [written for written, abnormal in judged if abnormal is not None]
            if flagged and not any(abnormal for _, abnormal in judged):
                yield f"{says} was expected and the record shows {flagged}"
            continue
        found = [converted for name, value, written, _ in readings
                 if measure.search(name) and value is not None
                 for converted in (_in_threshold_unit(conversion, value, written),) if converted is not None]
        if found and not any(holds(value) for value in found):
            yield f"{says} was expected and the record shows {found}"


def audit(cohort: str) -> Tuple[Counter, Dict[str, List[str]]]:
    """Count every finding in one cohort, keeping an example of each.

    Args:
        cohort: `train` or `eval`.

    Returns:
        (counts by finding, examples by finding).
    """
    _, emr_file = COHORTS[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    examples: Dict[str, List[str]] = defaultdict(list)
    for mrn, events in emr.items():
        for event in events:
            where = f"{mrn}:X{event['metadata']['event_index']}"
            for panel, absent in incomplete_panels(event):
                counts[f"{panel} missing {len(absent)} of its parameters"] += 1
                examples[f"{panel} missing {len(absent)} of its parameters"].append(
                    f"{where} has no {', '.join(absent[:4])}")
            for panel, says in broken_relationships(event):
                counts[f"{panel}: {says}"] += 1
                examples[f"{panel}: {says}"].append(where)
            for panel, says in disagreeing_flags(event):
                counts["a flag contradicting the result beside it"] += 1
                examples["a flag contradicting the result beside it"].append(f"{where} {panel} {says}")
            for says in contradicted_expectations(event):
                counts["a diagnosis its own numbers do not support"] += 1
                examples["a diagnosis its own numbers do not support"].append(f"{where} {says}")
    return counts, examples


def main() -> None:
    """Report every finding in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=2, help="how many examples to print per finding")
    arguments = parser.parse_args()
    for cohort in COHORTS:
        counts, examples = audit(cohort)
        print(f"\n=== {cohort}: {sum(counts.values())} findings")
        for finding, count in counts.most_common():
            print(f"  {count:6d}  {finding}")
            for example in examples[finding][:arguments.examples]:
                print(f"            e.g. {example}")


if __name__ == "__main__":
    main()
