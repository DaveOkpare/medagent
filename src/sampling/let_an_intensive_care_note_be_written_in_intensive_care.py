"""Record the setting an intensive care note is written in.

PT000438's eleventh visit is documented as an ICU Daily Progress Note: the patient is intubated
and mechanically ventilated, a central line is placed, the fluid balance is reported over the past
twenty-four hours, and the plan is to continue ICU monitoring and to consider a liver transplant
consult. Its care setting says "Emergency Department".

The record answers itself. Its own encounter summary reads "she received activated charcoal, a
rapid IV fluid bolus, and was admitted to the ICU for close monitoring and further toxicologic
management", and the note it is written beside is a day in that unit. The patient did arrive by
ambulance in the Emergency Department, and so do most intensive care patients; the setting names
where the encounter is recorded, and a day of intensive care is recorded in intensive care. So the
setting moves, in the record's metadata and in the plan's copy of it, which
`the_plan_beside_each_visit` keeps in step.

It is one visit in sixteen hundred. The fifty-one others whose setting says Emergency Department
beside an inpatient-shaped note are not this: each is a three or four day stay, with an
observation chart over days one to three or four and a note written day by day, of a patient who
arrived in the Emergency Department and was admitted. An Inpatient Note is the right shape for
that stay and the Emergency Department is where it began, and the prompt's own requirement --
"Outpatient/ED-discharge -> SOAP" -- is about a patient discharged from the Emergency Department,
which none of the fifty-one were. Their summaries say so too: they open with how the patient came
in, not with an admission to a ward.

Usage:
    python src/sampling/let_an_intensive_care_note_be_written_in_intensive_care.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.the_plan_beside_each_visit import kept_in_step, the_planned_event

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class AsTheSettingIsRecorded(NamedTuple):
    """One visit whose setting is not the one its note is written in."""

    mrn: str
    at: int
    was: str
    instead: str
    because: str


AS_THE_SETTING_IS_RECORDED: Dict[str, Tuple[AsTheSettingIsRecorded, ...]] = {
    "train": (
        AsTheSettingIsRecorded("PT000438", 11, "Emergency Department", "ICU / Intensive Care",
                              "a day of ventilated intensive care its own summary admits her to"),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def recorded(event: Dict[str, Any], patient: Dict[str, Any],
             row: AsTheSettingIsRecorded) -> bool:
    """Write one visit's own setting into the record and the plan's copy, in place.

    Args:
        event: The visit, whose metadata is rewritten in place.
        patient: The record, whose plan is brought in step.
        row: The visit and the two settings.

    Returns:
        Whether the setting was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the visit records neither setting.
    """
    metadata = event.get("metadata") or {}
    written = str(metadata.get("setting") or "")
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} is recorded in {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metadata["setting"] = row.instead
    kept_in_step(the_planned_event(patient.get("expected_event_timeline"), row.at), metadata)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Record one cohort's settings, counting what each note was written in."""
    seeds_file, chart_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in seeds}
    counts: Dict[str, int] = {}
    for row in AS_THE_SETTING_IS_RECORDED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        patient = by_record.get(row.mrn)
        if event is None or patient is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if recorded(event, patient, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(DATA_DIR / chart_file, chart)
        write(DATA_DIR / seeds_file, seeds)
    return counts


def main() -> None:
    """Record the setting an intensive care note is written in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
