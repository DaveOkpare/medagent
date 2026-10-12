"""
Keeps the plan a patient was written from in step with the record of what happened.

Every patient carries an `expected_event_timeline`: one entry per visit, holding the date, care
setting and severity that visit was planned to have, beside the summary it was written from. The
record of the visit itself carries the same three facts in its metadata. They are meant to agree,
and the viewer reports it when they do not -- a plan saying "Emergency Department" beside a record
saying "Outpatient Clinic" is a patient whose own file disagrees with itself.

So any pass that moves a visit's date, setting or severity has to move the plan's copy with it.
Doing that in each pass separately is how the two drift apart, which is what happened: correcting
thirty severities and eleven settings in the record left thirteen patients whose plan still
described the visit the record no longer did.

Usage:
    from sampling.the_plan_beside_each_visit import kept_in_step, the_planned_event
    python src/sampling/the_plan_beside_each_visit.py [--dry-run]   # reconcile every plan
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# Which field in the plan holds the same fact as which field in the record.
THE_SAME_FACT: Tuple[Tuple[str, str], ...] = (
    ("planned_date_offset", "date_offset"),
    ("care_setting", "setting"),
    ("severity", "severity"),
)


def the_planned_event(timeline: Optional[Sequence[Dict[str, Any]]],
                      event_index: int) -> Optional[Dict[str, Any]]:
    """The plan's entry for one visit.

    Args:
        timeline: The patient's `expected_event_timeline`.
        event_index: Which visit.

    Returns:
        The entry, or `None` if the plan holds none for that visit.
    """
    for planned in timeline or []:
        if int(planned.get("event_index") or 0) == event_index:
            return planned
    return None


def kept_in_step(planned: Optional[Dict[str, Any]], metadata: Dict[str, Any]) -> int:
    """Copies a visit's date, setting and severity into the plan's entry for it.

    Args:
        planned: The plan's entry for the visit, changed in place.
        metadata: The visit's own metadata, which is the authority.

    Returns:
        How many of the plan's fields changed.
    """
    if planned is None:
        return 0
    changed = 0
    for in_the_plan, in_the_record in THE_SAME_FACT:
        recorded = metadata.get(in_the_record)
        if recorded is not None and planned.get(in_the_plan) != recorded:
            planned[in_the_plan] = recorded
            changed += 1
    return changed


def in_step_for(patient: Dict[str, Any], encounters: Any) -> int:
    """Brings one patient's whole plan in step with their record.

    Args:
        patient: The patient, whose timeline is changed in place.
        encounters: The patient's visits, which are the authority.

    Returns:
        How many of the plan's fields changed.
    """
    timeline = patient.get("expected_event_timeline")
    changed = 0
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        changed += kept_in_step(
            the_planned_event(timeline, int(metadata.get("event_index") or 0)), metadata)
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Brings one cohort's plans in step with its records.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        How many patients and fields changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    fields = patients_touched = 0
    for patient in patients:
        changed = in_step_for(patient, emr.get(patient["mrn_no"]))
        fields += changed
        patients_touched += 1 if changed else 0
    if fields and not dry_run:
        write(DATA_DIR / patient_file, patients)
    return {"patients": patients_touched, "fields": fields}


def main() -> None:
    """Bring every plan in step with the record of what happened."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
