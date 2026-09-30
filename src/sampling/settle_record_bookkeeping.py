"""
Makes each patient's own record of itself agree with what the record holds.

Three fields describe a patient's record rather than their health, and every pass that wrote a visit
left them behind. `expected_num_encounters` says how many visits the record holds and 177 patients now
give the wrong number. `has_clinical_notes` says whether the patient has any record at all, and twelve
patients say they have none while holding visits. And a patient's conversations mark one session as the
current one, which nine patients created by moving an illness never had.

None of this is clinical content: each of the three is a fact about the record that the record itself
answers. They are counted and set from it.

Usage:
    python src/sampling/settle_record_bookkeeping.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}


def settle(patient: Dict[str, Any], events: List[Dict[str, Any]], seed: Dict[str, Any],
           tally: Counter) -> int:
    """Set one patient's three bookkeeping fields from their own record.

    Args:
        patient: The patient's biodata entry, corrected in place.
        events: The patient's encounters.
        seed: The patient's session seed, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    if patient.get("expected_num_encounters") != len(events):
        patient["expected_num_encounters"] = len(events)
        tally["a record that gave the wrong number of visits"] += 1
        changed += 1
    if events and patient.get("has_clinical_notes") is False:
        patient["has_clinical_notes"] = True
        tally["a patient recorded as having no record at all"] += 1
        changed += 1
    if _mark_the_current_session(seed):
        tally["conversations with no current session among them"] += 1
        changed += 1
    return changed


def _mark_the_current_session(seed: Dict[str, Any]) -> bool:
    """Mark the most recent session as the current one, where none is marked.

    A patient's conversations are read as a history with one of them happening now, and the most
    recent is the one that is.

    Args:
        seed: The patient's session seed, corrected in place.

    Returns:
        Whether a session was marked.
    """
    sessions = seed.get("sessions") or []
    if not sessions or any(session.get("is_current") for session in sessions):
        return False
    latest = min(sessions, key=lambda session: abs(days_ago(str(session.get("date_offset") or "")) or 0.0))
    latest["is_current"] = True
    return True


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Set every patient's bookkeeping fields in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was corrected.
    """
    patient_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        settle(patient, emr.get(mrn) or [], seeds.get(mrn) or {}, tally)
    if not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Makes each patient's own record of itself agree with what the record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} fields settled")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
