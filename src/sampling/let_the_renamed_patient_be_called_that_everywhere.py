"""Carry a corrected name through the record that still uses the old one.

A patient's name is quoted in their own notes, in every planned encounter summary on their timeline,
and in the brief of every segment that mentions them. Correcting the header alone leaves the rest
calling them something else, which the viewer reads as a chat about somebody who is not the patient.

Only the patient's own record is touched: the old name is a real name that other patients keep.

Five surnames have lost the particle that is part of them. Three patients are called "Merwe" and
two "Wyk", where the corpus's other eight write "van der Merwe" and "van Wyk" -- the particle is
not a middle name, it is the first half of the surname, and "Merwe" alone is not a South African
name. Restoring it means the new name contains the old one, so the pattern refuses a mention that
already carries the particle; otherwise a second run would write "van der van der Merwe".

A fourth record spells its own patient's given name two ways: twenty-seven mentions of Namutebi
and three of Nametebi, two of them inside one note.

One of the five then shares a name with somebody. "Deborah Wyk" becomes a second "Deborah van
Wyk", and no two patients in this corpus share a name -- which is also why the misspelling
survived. Her given name is quoted five times in her own record against the other Deborah's
ninety-nine, so she is the one who takes a different Afrikaans given name from the same pool.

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

# The name the record was written with, and the one the header now holds.
AS_THEY_ARE_NOW_CALLED: Dict[str, Tuple[Tuple[str, str], ...]] = {
    # A Yoruba given name on a Hausa surname, in a Hausa, Muslim household.
    "PT000705": (("Adebayo", "Bashir"),),
    # A surname written without the particle that is the first half of it.
    "PT000591": (("Merwe", "van der Merwe"),),
    "PT000632": (("Merwe", "van der Merwe"),),
    "PT000966": (("Merwe", "van der Merwe"),),
    "PT001273": (("Wyk", "van Wyk"),),
    # And the one whose restored surname would make her a second Deborah van Wyk.
    "PT001315": (("Wyk", "van Wyk"), ("Deborah", "Marli")),
    # A given name misspelled in three of the places that quote it.
    "PT000064": (("Nametebi", "Namutebi"),),
}


def the_pattern_for(was: str, instead: str) -> "re.Pattern[str]":
    """The old name as a whole word, refusing one the new name already carries.

    Restoring a surname's particle leaves the old name inside the new one, so a plain word-bounded
    pattern would match again on the next run and prefix the particle twice.

    Args:
        was: The name the record was written with.
        instead: The name it should use.

    Returns:
        The pattern to replace.
    """
    carried = instead[:instead.index(was)] if was in instead else ""
    refuse = rf"(?<!{re.escape(carried)})" if carried else ""
    return re.compile(rf"{refuse}(?<![\w-]){re.escape(was)}(?![\w-])")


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


def the_correction_carried(held: Dict[str, Any], mrn: str,
                           correction: Tuple[str, str]) -> Dict[str, int]:
    """Carry one patient's one name correction through every file that mentions them.

    Args:
        held: Each file's contents, by file name.
        mrn: The patient's medical record number.
        correction: The name the record was written with, and the one to use.

    Returns:
        How many strings changed, by the file they are in.
    """
    was, instead = correction
    pattern = the_pattern_for(was, instead)
    patients_file, emr_file, seeds_file = (name for name in held)
    moved: Dict[str, int] = {}
    for patient in held[patients_file]:
        if patient["mrn_no"] == mrn:
            _, took = the_record_renamed(patient, pattern, instead)
            moved[patients_file] = moved.get(patients_file, 0) + took
    for name in (emr_file, seeds_file):
        if held[name].get(mrn) is not None:
            _, took = the_record_renamed(held[name][mrn], pattern, instead)
            moved[name] = moved.get(name, 0) + took
    return {name: took for name, took in moved.items() if took}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Carry every correction through one cohort's records."""
    files = {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
             for name in COHORT_FILES[cohort]}
    moved = 0
    touched = set()
    for mrn, corrections in AS_THEY_ARE_NOW_CALLED.items():
        for correction in corrections:
            for name, took in the_correction_carried(files, mrn, correction).items():
                moved += took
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
