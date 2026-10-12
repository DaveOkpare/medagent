"""
Names the chronic kidney disease that twenty-one records measure over and over and never diagnose.

EV000060 is eighty-four. Twelve visits across twenty-two months measure a filtration rate between
six and twenty-nine, and it never once goes back up. Her problem list says hypertension and HIV on
antiretroviral therapy. It does not say kidney failure, no visit codes it, nobody refers her, and
nothing in her record explains why she is being given drugs at reduced doses.

Twenty more records do the same, PT000146 for thirteen visits over two years and EV000063 over
four. Fourteen of the twenty-one never name a kidney anywhere at all.

Reduced function for three months is what chronic kidney disease means, so the test here is not one
low reading but a fall that does not come back: every filtration rate after the last normal one
must be under thirty, there must be at least two of them, and they must span at least ninety days.
That distinction matters, and dropping it costs accuracy in both directions. PT000056 has readings
of five and of ninety-five -- two separate acute injuries, each recovering fully, which is not
chronic disease and is not listed here. And the reverse: a single low reading on one bad day is
how a reviewer's "worst value ever recorded" test turns four real problems into a hundred and
sixty-three.

Each record gets the stage its own most recent sustained reading puts it in, on the problem list
where a clinic keeps it, and the diagnosis at each visit that measured it -- because a visit that
measures a filtration rate of seven and writes nothing down is the fault, not the problem list.
Every one of the twenty-one already carries the cause on their list: hypertension, type 2 diabetes,
HIV, chronic liver disease.

Usage:
    python src/sampling/let_the_record_name_the_kidney_it_measures.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
A_FIGURE = re.compile(r"\s*(-?[\d.]+)")
# Reduced function for three months is chronic kidney disease; below that it is an acute injury.
IT_IS_CHRONIC_AFTER_DAYS = 90.0
# What counts as reduced, and what counts as having come back.
REDUCED = 30.0
RECOVERED = 60.0
# Any of these words anywhere means the record has already named the kidney.
A_KIDNEY_NAMED = re.compile(
    r"kidney|renal|nephr|dialysis|\bCKD\b|\bAKI\b|glomerul|uraemi|uremi|"
    r"acute tubular|hepatorenal|haemofiltration|hemofiltration|transplant", re.I)


class TheStageItIsIn(NamedTuple):
    """One stage of chronic kidney disease.

    Attributes:
        above: The filtration rate at or above which the patient is not in this stage.
        name: What the stage is called.
        code: Its code in the WHO classification.
    """

    above: float
    name: str
    code: str


# The stages, by filtration rate, worst first.
THE_STAGES: Tuple[TheStageItIsIn, ...] = (
    TheStageItIsIn(15.0, "Chronic kidney disease, stage 5 (kidney failure)", "N18.5"),
    TheStageItIsIn(30.0, "Chronic kidney disease, stage 4", "N18.4"),
)


def the_stage_for(rate: float) -> Optional[TheStageItIsIn]:
    """Which stage of chronic kidney disease a filtration rate puts a patient in.

    Args:
        rate: The filtration rate in mL/min/1.73 m2.

    Returns:
        The stage, or `None` if the rate is not reduced enough to stage here.
    """
    for stage in THE_STAGES:
        if rate < stage.above:
            return stage
    return None


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((encounter.get("metadata") or {}).get("date_offset") or ""))


def the_rate_each_visit_ends_on(
        encounters: Any) -> List[Tuple[float, float, Dict[str, Any]]]:
    """The last filtration rate of each visit, newest visit last.

    A visit holds one panel per day of an admission, so the rate the visit ends on is the rate the
    patient went home with -- which is the one that says whether the kidney recovered.

    Args:
        encounters: The patient's visits.

    Returns:
        `(days before today, rate, visit)`, oldest first.
    """
    found: List[Tuple[float, float, Dict[str, Any]]] = []
    for encounter in encounters or []:
        days = _days_ago(encounter)
        if days is None:
            continue
        measured: List[Tuple[Any, float]] = []
        for panel in encounter.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                if "glomerul" not in str(metric.get("name") or "").lower():
                    continue
                figure = A_FIGURE.match(str(metric.get("observed_value") or ""))
                if figure:
                    measured.append((panel.get("day") or 0, float(figure.group(1))))
        if measured:
            found.append((days, sorted(measured)[-1][1], encounter))
    return sorted(found, key=lambda item: -item[0])


def the_visits_it_never_came_back_from(
        encounters: Any) -> List[Tuple[float, float, Dict[str, Any]]]:
    """Every visit after the kidney last had normal function, where it never recovered.

    Args:
        encounters: The patient's visits.

    Returns:
        Those visits, oldest first, or an empty list where the function is not chronically reduced.
    """
    measured = the_rate_each_visit_ends_on(encounters)
    since = measured
    for position in range(len(measured) - 1, -1, -1):
        if measured[position][1] >= RECOVERED:
            since = measured[position + 1:]
            break
    if len(since) < 2 or any(rate >= REDUCED for _, rate, _ in since):
        return []
    if since[0][0] - since[-1][0] < IT_IS_CHRONIC_AFTER_DAYS:
        return []
    return since


def _everything_said(patient: Dict[str, Any], encounters: Any) -> str:
    """Everything a record names, on the problem list and in the coding."""
    listed = " | ".join(str(condition) for condition in patient.get("medical_conditions") or [])
    coded = " | ".join(str(item.get("name") or "") for encounter in encounters or []
                       for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
    return f"{listed} | {coded}"


def names_a_kidney(patient: Dict[str, Any]) -> bool:
    """Whether a patient's problem list already says something about a kidney.

    Args:
        patient: The patient.

    Returns:
        `True` if the problem list names one.
    """
    return bool(A_KIDNEY_NAMED.search(
        " | ".join(str(condition) for condition in patient.get("medical_conditions") or [])))


def named_for(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Names the chronic kidney disease one record measures and never diagnoses.

    Args:
        patient: The patient, whose problem list is changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        What changed.
    """
    if names_a_kidney(patient):
        return Counter()
    since = the_visits_it_never_came_back_from(encounters)
    if not since:
        return Counter()
    stage = the_stage_for(since[-1][1])
    if stage is None:
        return Counter()
    changed: Counter = Counter()
    patient["medical_conditions"] = list(patient.get("medical_conditions") or []) + [stage.name]
    changed[f"{stage.name}, put on a problem list"] += 1
    for _, _, encounter in since:
        metadata = encounter.get("metadata") or {}
        diagnoses = metadata.setdefault("diagnoses", [])
        if any(A_KIDNEY_NAMED.search(str(item.get("name") or "")) for item in diagnoses):
            continue
        diagnoses.append({"name": stage.name, "icd10_code": stage.code})
        changed["coded at a visit that measured it"] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Names the chronic kidney disease one cohort measures and never diagnoses.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(named_for(patient, emr.get(patient["mrn_no"])))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / emr_file, emr)
    return dict(changed)


def main() -> None:
    """Let every record name the kidney disease it has been measuring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
