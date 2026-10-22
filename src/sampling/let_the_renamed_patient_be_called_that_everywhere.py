"""Carry a corrected given name through the record that still uses the old one.

A patient's name is quoted in their own notes, in every planned encounter summary on their timeline,
and in the brief of every segment that mentions them. Correcting the header alone leaves the rest
calling them something else, which the viewer reads as a chat about somebody who is not the patient.

Only the patient's own record is touched: the old name is a real name that other patients keep.

Usage:
    python src/sampling/let_the_renamed_patient_be_called_that_everywhere.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The given name the record was written with, and the one the header now holds.
AS_THEY_ARE_NOW_CALLED: Dict[str, Tuple[str, str]] = {
    # A Yoruba given name on a Hausa surname, in a Hausa, Muslim household.
    "PT000705": ("Adebayo", "Bashir"),
}


def the_record_renamed(payload: Any, was: re.Pattern, instead: str) -> Tuple[Any, int]:
    """One patient's record with every mention of the old given name replaced.

    Args:
        payload: Any part of the record: a string, a list or a mapping.
        was: The old name, as a word-bounded pattern.
        instead: The name to use.

    Returns:
        The part, and how many strings changed in it.
    """
    if isinstance(payload, str):
        settled = was.sub(instead, payload)
        return settled, int(settled != payload)
    if isinstance(payload, list):
        moved = 0
        for position, entry in enumerate(payload):
            payload[position], took = the_record_renamed(entry, was, instead)
            moved += took
        return payload, moved
    if isinstance(payload, dict):
        moved = 0
        for key, entry in payload.items():
            payload[key], took = the_record_renamed(entry, was, instead)
            moved += took
        return payload, moved
    return payload, 0


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Carry every correction through one cohort's records."""
    files = {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
             for name in COHORT_FILES[cohort]}
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    moved = 0
    touched = set()
    for mrn, (was, instead) in AS_THEY_ARE_NOW_CALLED.items():
        pattern = re.compile(rf"(?<![\w-]){re.escape(was)}(?![\w-])")
        for patient in files[patients_file]:
            if patient["mrn_no"] != mrn:
                continue
            _, took = the_record_renamed(patient, pattern, instead)
            moved += took
            if took:
                touched.add(patients_file)
        for name, held in ((emr_file, files[emr_file].get(mrn)),
                           (seeds_file, files[seeds_file].get(mrn))):
            if held is None:
                continue
            _, took = the_record_renamed(held, pattern, instead)
            moved += took
            if took:
                touched.add(name)
    if touched and not dry_run:
        for name in touched:
            write(DATA_DIR / name, files[name])
    return {"a mention of the old name carried over": moved} if moved else {}


def main() -> None:
    """Let the renamed patient be called that everywhere."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
