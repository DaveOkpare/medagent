"""
Takes one woman's kidney off dialysis-range failure and gives her the disease her life can hold.

PT000376 is thirty-eight, and her record stages her kidney at five -- failure, the stage that ends
in dialysis or a transplant -- from a hypertensive emergency three years ago onwards. Inside that
staging she conceives, carries to thirty-four weeks, develops eclampsia and delivers a live baby at
term, without dialysis. That happens; it is reported; it is also rare enough that putting it in the
training half of a corpus teaches a model that it is ordinary. It belongs in the benchmark, where a
rare thing is the point, and `let_the_benchmark_hold_the_rare_pregnancy.py` puts it there.

What her own record supports instead is stage 3b. The figures were never a trajectory at all: the
same creatinine of 468 umol/L, which is a rate of ten, is written at twelve visits across three
years, while the admission beside one of them reports 87 -- a normal kidney -- in the same month.
A number repeated twelve times is not a measurement, and two numbers three hundred and eighty
apart in one month are not the same patient.

So the three years are given the course they actually describe. The hypertensive emergency in
intensive care is an acute injury on top of early disease: the rate bottoms out at ten on the first
day and climbs back across the five days the admission drew blood, which is what relieving an
injury looks like and is where a figure of 468 honestly belongs. What it recovers to is a rate in
the middle thirties, and that is where she stays -- dipping again at the second hypertensive
emergency and at both hyperosmolar admissions, recovering each time, drifting slowly worse. Her
pre-eclampsia then reads as what pre-eclampsia on stage 3b disease reads as, which is the commonest
way chronic kidney disease and pregnancy meet.

Every figure here is the creatinine that gives this patient that rate at her age and sex, found by
`hold_the_kidney_to_its_stage.the_creatinine_for`, so the two numbers on each report agree by
construction rather than by luck.

The course never improves on itself either, which took a correction. An injury may dip and recover,
but only back to the best the kidney had already managed, never past it -- so the visit a month
after an admission that recovered to a rate of thirty-three cannot report thirty-four.
`hold_the_failing_kidney_to_its_course` is right to refuse that, and it refused it on every run
until the figures here stopped asking for it.

Usage:
    python src/sampling/let_the_kidney_fall_short_of_failure.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import filtration_rate
from sampling.hold_the_kidney_on_its_level import (
    A_FILTRATION_RATE,
    CREATININE,
    LEADING_NUMBER,
    THE_HIGHEST_RATE_REPORTED,
    _as_written,
)
from sampling.hold_the_kidney_to_its_stage import the_creatinine_for

DATA_DIR = ROOT / "data"
PATIENT_FILE = "patients.json"
EMR_FILE = "emr.json"

WHOSE_KIDNEY = "PT000376"
# Stage 3b is a rate of thirty to forty-four. The staging pass reads the digit, so the record says
# stage 3 and the band it is held to is stage 3's.
WAS_STAGED = "Chronic kidney disease, stage 5 (kidney failure)"
IS_STAGED = "Chronic kidney disease, stage 3b"
AS_CODED = "N18.3"
# The intensive-care admission reports a creatinine of 468 and codes only the hypertensive
# emergency that caused it. With no injury named, the record is asserting that 468 is simply what
# her kidney does -- which is why `hold_the_failing_kidney_to_its_course` read it as her chronic
# level and dragged every later reading back up to it, undoing this pass twice before the cause was
# found. A hypertensive emergency that takes the filtration rate to ten and gives most of it back
# over five days is an acute kidney injury, and the record has to say so for the three years after
# it to mean anything.
# The same gap appears at both hyperosmolar admissions: the osmotic diuresis of a blood sugar that
# high dries a patient out and drops the filtration, and each of those visits reports the drop
# without naming the cause, so each one in turn became the new level she could never climb back
# past. A dip that nothing explains is not a dip, it is a decline.
AN_INJURY_THESE_ADMISSIONS_CAUSED: Dict[int, Dict[str, str]] = {
    3: {"name": "Acute kidney injury on chronic kidney disease, stage 3", "icd10_code": "N17.9"},
    18: {"name": "Acute kidney injury from osmotic diuresis and dehydration",
         "icd10_code": "N17.9"},
    21: {"name": "Acute kidney injury from osmotic diuresis and dehydration",
         "icd10_code": "N17.9"},
}
# Her problem list named the stage and named a virus she is not dying of.
THE_PROBLEM_LIST_SHOULD_READ = {
    WAS_STAGED: IS_STAGED,
    "End-stage HIV/AIDS palliative care": "HIV infection",
}
# The filtration rate each reading should report, in the order the visit's reports hold them. The
# acute admissions carry one figure per day of blood drawn; the clinic visits carry one.
THE_RATE_AT_EACH_READING: Dict[int, Tuple[float, ...]] = {
    3: (10.0, 14.0, 19.0, 25.0, 30.0),      # hypertensive emergency in intensive care: an injury
    7: (34.0,),                             # eclampsia at thirty-four weeks
    11: (34.0,),
    12: (25.0,),                            # a second hypertensive emergency, coded as an injury
    15: (33.0,),
    18: (24.0, 27.0, 30.0, 32.0, 33.0),     # hyperosmolar state: dehydration, then correction
    19: (33.0,),
    20: (33.0,),
    21: (25.0, 28.0, 30.0, 32.0, 33.0),     # and again
    22: (33.0,),
    23: (32.0, 32.0, 32.0, 32.0, 32.0, 32.0),  # mumps meningitis: the kidney is not involved
    24: (32.0,),
    25: (31.0,),
}


def every_reading_in(encounter: Dict[str, Any]) -> Any:
    """Every creatinine in one visit's reports, in the order the reports hold them.

    Args:
        encounter: The visit.

    Returns:
        Each creatinine metric, and the panel it sits in.
    """
    for panel in encounter.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if CREATININE.search(str(metric.get("name") or "")):
                yield metric, panel


def the_rate_beside(panel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The filtration rate reported on the same panel as a creatinine.

    Args:
        panel: The report.

    Returns:
        The metric, or `None` where the report states no rate.
    """
    for metric in panel.get("metrics") or []:
        if A_FILTRATION_RATE.search(str(metric.get("name") or "").strip()):
            return metric
    return None


def written_as(metric: Dict[str, Any], figure: float) -> None:
    """Writes one figure onto a metric in the unit that metric already uses.

    Args:
        metric: The reading, changed in place.
        figure: The figure to write.
    """
    written = str(metric.get("observed_value") or "")
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    metric["observed_value"] = f"{figure:.0f} {unit}".strip()


def the_course_her_record_describes(patient: Dict[str, Any],
                                    encounters: Any) -> Counter:
    """Writes the rate and the creatinine her record describes, visit by visit.

    Args:
        patient: The patient, read for the age and sex the equation needs.
        encounters: Her visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for encounter in encounters or []:
        event = int(((encounter.get("metadata") or {}).get("event_index")) or 0)
        wanted = THE_RATE_AT_EACH_READING.get(event)
        if wanted is None:
            continue
        for position, (metric, panel) in enumerate(every_reading_in(encounter)):
            rate = wanted[min(position, len(wanted) - 1)]
            creatinine = the_creatinine_for(rate, patient)
            if creatinine is None:
                continue
            was = str(metric.get("observed_value") or "")
            metric["observed_value"] = _as_written(was, creatinine)
            metric["is_abnormal"] = True
            if metric["observed_value"] != was:
                changed["a creatinine put on the course her record describes"] += 1
            beside = the_rate_beside(panel)
            if beside is not None:
                settled = filtration_rate(creatinine, float(patient.get("age") or 0.0),
                                          str(patient.get("sex") or "F"))
                if settled is not None:
                    was_rate = str(beside.get("observed_value") or "")
                    written_as(beside, min(settled, THE_HIGHEST_RATE_REPORTED))
                    if str(beside.get("observed_value")) != was_rate:
                        changed["a filtration rate recomputed from it"] += 1
    return changed


def the_injury_named(encounters: Any) -> Counter:
    """Codes the acute kidney injuries these admissions describe but never named.

    Args:
        encounters: Her visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        injury = AN_INJURY_THESE_ADMISSIONS_CAUSED.get(int(metadata.get("event_index") or 0))
        if injury is None:
            continue
        diagnoses = metadata.setdefault("diagnoses", [])
        if any(str(one.get("name") or "") == injury["name"] for one in diagnoses):
            continue
        diagnoses.append(dict(injury))
        changed["the injury the admission caused, named"] += 1
    return changed


def staged_at_what_she_has(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Renames the stage her record codes, in her problem list and at every visit.

    Args:
        patient: The patient, changed in place.
        encounters: Her visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    listed = patient.get("medical_conditions") or []
    patient["medical_conditions"] = [THE_PROBLEM_LIST_SHOULD_READ.get(entry, entry)
                                     for entry in listed]
    changed["an entry on the problem list renamed"] += sum(
        1 for entry in listed if entry in THE_PROBLEM_LIST_SHOULD_READ)
    for encounter in encounters or []:
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
            if str(diagnosis.get("name") or "") != WAS_STAGED:
                continue
            diagnosis["name"] = IS_STAGED
            diagnosis["icd10_code"] = AS_CODED
            changed["a visit's staging renamed"] += 1
    return changed


def main() -> None:
    """Let this kidney fall short of failure, as her own record describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients = json.loads((DATA_DIR / PATIENT_FILE).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    patient = next((one for one in patients if one.get("mrn_no") == WHOSE_KIDNEY), None)
    if patient is None:
        print(json.dumps({"changed": {}}, indent=1))
        return
    encounters = emr.get(WHOSE_KIDNEY) or []
    changed = staged_at_what_she_has(patient, encounters)
    changed.update(the_injury_named(encounters))
    changed.update(the_course_her_record_describes(patient, encounters))
    if changed and not arguments.dry_run:
        write(DATA_DIR / PATIENT_FILE, patients)
        write(DATA_DIR / EMR_FILE, emr)
    print(json.dumps({"changed": dict(changed)}, indent=1))


if __name__ == "__main__":
    main()
