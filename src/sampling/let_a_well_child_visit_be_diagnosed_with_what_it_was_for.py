"""Let a well-child visit be diagnosed with what it was for.

Every visit in the corpus carries a coded diagnosis but one: PT000189's ninth, an outpatient
well-child visit at sixteen months whose note is an immunisation round and a growth check. Its
assessment reads "Immunisation status up-to-date -- MMR, Tdap, IPV, PCV13 and vitamin A administered
today" and "Growth and development appropriate for age", and the visit is not related to any
condition on the problem list.

The corpus's other routine child checks are coded `Z00.1` ("Routine child health examination", seven
times) and its immunisation visits `Z23`; this visit is both, so it takes both, worded as they are.
The timeline's diagnosis highlight reads as `PT000160`'s well-child visit does.

Usage:
    python src/sampling/let_a_well_child_visit_be_diagnosed_with_what_it_was_for.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PATIENT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}


class AsTheVisitIsDiagnosed(NamedTuple):
    """A visit with no diagnosis, and the diagnoses and highlight it is given.

    Attributes:
        mrn: The patient's record number.
        event_index: The visit's `metadata.event_index`.
        diagnoses: The coded diagnoses, as the corpus writes them.
        highlight: The timeline's diagnosis highlights for the visit.
    """

    mrn: str
    event_index: int
    diagnoses: Tuple[Dict[str, str], ...]
    highlight: Tuple[str, ...]


AS_THE_VISIT_IS_DIAGNOSED: Dict[str, Tuple[AsTheVisitIsDiagnosed, ...]] = {
    "train": (
        AsTheVisitIsDiagnosed(
            "PT000189", 9,
            ({"name": "Routine child health examination", "icd10_code": "Z00.1"},
             {"name": "Encounter for immunization", "icd10_code": "Z23"}),
            ("Routine child growth and development check",)),
    ),
    "eval": (),
}


def the_visit_diagnosed(event: Dict[str, Any], row: AsTheVisitIsDiagnosed) -> bool:
    """Give a visit with no diagnosis the diagnoses a row names, in place.

    Args:
        event: The visit, corrected in place.
        row: The diagnoses to write.

    Returns:
        Whether the diagnoses were written, which is `False` once the visit has any.
    """
    if event["metadata"]["diagnoses"]:
        return False
    event["metadata"]["diagnoses"] = [dict(diagnosis) for diagnosis in row.diagnoses]
    return True


def _the_event_at(events: List[Dict[str, Any]], row: AsTheVisitIsDiagnosed) -> Dict[str, Any]:
    """The visit a row names.

    Raises:
        ValueError: If the record has no such visit.
    """
    for event in events:
        if event["metadata"]["event_index"] == row.event_index:
            return event
    msg = f"No event {row.event_index} in {row.mrn}"
    raise ValueError(msg)


def _the_timeline_entry(patient: Dict[str, Any], row: AsTheVisitIsDiagnosed) -> Dict[str, Any]:
    """The timeline entry a row names."""
    return next(entry for entry in patient["expected_event_timeline"]
                if entry["event_index"] == row.event_index)


def _the_highlight_written(patient: Dict[str, Any], row: AsTheVisitIsDiagnosed) -> bool:
    """Write a row's diagnosis highlight into an empty timeline entry, in place."""
    highlights = _the_timeline_entry(patient, row)["key_highlights"]
    if highlights["diagnosis_highlights"]:
        return False
    highlights["diagnosis_highlights"] = list(row.highlight)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Diagnose one cohort's bare visits and their timeline entries."""
    chart_path, patient_path = DATA_DIR / CHART_FILES[cohort], DATA_DIR / PATIENT_FILES[cohort]
    charts, patients = read(chart_path), {p["mrn_no"]: p for p in read(patient_path)}
    rows = AS_THE_VISIT_IS_DIAGNOSED[cohort]
    visits = sum(the_visit_diagnosed(_the_event_at(charts[row.mrn], row), row) for row in rows)
    highlights = sum(_the_highlight_written(patients[row.mrn], row) for row in rows)
    if not dry_run:
        if visits:
            write(chart_path, charts)
        if highlights:
            write(patient_path, list(patients.values()))
    return {"visits diagnosed": visits, "timeline highlights written": highlights}


def main() -> None:
    """Let each bare well-child visit be diagnosed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES}))


if __name__ == "__main__":
    main()
