"""Let the reason a patient came today be one their own life could have given them.

A brief says what brought the patient to the assistant, drawn by `presentation_axes.prompted_today`
from a pool the patient's circumstances widen and their record narrows. The narrowing stopped short
of the record's plainest facts. A patient with no condition on file was here because they had "run
out of the tablets they were managing on" on 151 segments of the main cohort and 51 of the eval,
or because "the last refill cost more than they expected" on 86 and 28. A child of eight or under
had "a fast coming up that they are not sure their condition allows", a pre-school child had
"the baby has been different for two nights running", a young adult at university had "a note sent
home from school" or had been "kept out of games", and a cattle herder and a fisherman had
"planting cannot wait".

The generator now refuses each of those, so a rebuild cannot restore them, and this takes them out of
the briefs already written. The clause is one item in a semicolon-separated list inside the persona
sentence, so it goes with its separator and the sentence reads on, which is how
`let_a_dispatch_be_prompted_by_something_urgent` removes one. Removing is what the record supports:
choosing another motive would be writing one. A motive that merely sits oddly beside a condition --
tablets run out on a necrotising fasciitis -- is a judgement about the condition and stays; only a
motive the patient's own record forbids goes.

Usage:
    python src/sampling/let_a_motive_be_one_the_patient_could_have_had.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.presentation_axes import what_a_patient_could_not_have_been_prompted_by
from sampling.let_a_dispatch_be_prompted_by_something_urgent import the_clause_removed

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}


def settled(patient: Dict[str, object], record: Dict[str, object]) -> int:
    """Take out of one record's briefs every motive its patient's own life rules out, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many clauses went.
    """
    forbidden = what_a_patient_could_not_have_been_prompted_by(patient)
    removed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            for motive in (one for one in forbidden if one in details):
                details = the_clause_removed(details, motive)
                removed += 1
            segment["details"] = details
    return removed


def _cohort(cohort: str, dry_run: bool) -> int:
    """Settle one cohort."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients, seeds = read(DATA_DIR / patient_file), read(DATA_DIR / seed_file)
    removed = sum(settled(patient, seeds.get(patient["mrn_no"]) or {}) for patient in patients)
    if removed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return removed


def main() -> None:
    """Let every brief's motive be one its patient could have had."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}))


if __name__ == "__main__":
    main()
