"""
Says "not displaced" on the eval records that are not displaced.

`displacement_status` is optional, and the two cohorts treat it differently. In the main cohort
1,415 of 1,456 records say "Not displaced" outright and not one is left empty; in the eval cohort
457 of 495 are empty and only ten say it. The field is the same field and the lives behind it are
the same lives, so a model reading an eval record sees a gap where a main record states a fact.

Nothing in those 457 records says they are displaced. None of them lives in a camp: they are rural,
urban, in a peri-urban informal settlement or in an urban slum, none of which is a place anybody
was moved to. Forty-four of them hold the word in a note, and all
forty-four are something else -- a "displaced" fracture of the radius and ulna, a "prayer camp" a
patient spent weeks at before his psychosis -- and none is about leaving home.

So the field says what the record says. The twenty-eight eval records that carry a real
displacement, and the ten that already say they carry none, are left exactly as they are.

Usage:
    python src/sampling/let_the_displacement_field_say_what_the_record_says.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

NOBODY_MOVED_THEM = "Not displaced"
# A home that is itself a displacement, which no record filled in this way has. "Settlement" alone
# is not one: a hundred and three of these records live in a peri-urban informal settlement and
# forty-eight in an urban slum, and neither is a camp anybody was moved to.
A_PLACE_PEOPLE_ARE_MOVED_TO = re.compile(r"\bcamp\b|refugee|\bIDP\b", re.I)
# What a record says when somebody has left home. "Displaced" on its own is not read: it is the
# orthopaedic word for a broken bone in forty-four of these records and nothing else.
THE_RECORD_SAYS_THEY_MOVED = re.compile(
    r"internally displaced|displaced by|displaced during|displaced from|displaced person"
    r"|refugee|fled (?:the|their|his|her)|IDP camp|resettl", re.I)


def the_record_says_they_moved(encounters: Any) -> bool:
    """Whether a record says this patient has left home.

    Args:
        encounters: The patient's visits.

    Returns:
        Whether anything in them is about displacement.
    """
    return bool(THE_RECORD_SAYS_THEY_MOVED.search(json.dumps(encounters or [], ensure_ascii=False)))


def settled(patient: Dict[str, Any], encounters: Any) -> int:
    """Say "not displaced" on one record that is not, in place.

    Args:
        patient: The patient, changed in place.
        encounters: Their visits, read for any displacement the header does not hold.

    Returns:
        `1` where the field was filled, `0` otherwise.
    """
    culture = patient.get("sociocultural")
    if not isinstance(culture, dict) or culture.get("displacement_status") is not None:
        return 0
    if A_PLACE_PEOPLE_ARE_MOVED_TO.search(str(culture.get("residence_type") or "")):
        return 0
    if the_record_says_they_moved(encounters):
        return 0
    culture["displacement_status"] = NOBODY_MOVED_THEM
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's displacement fields."""
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    filled = sum(settled(patient, emr.get(patient["mrn_no"])) for patient in patients)
    if filled and not dry_run:
        write(DATA_DIR / patient_file, patients)
    left = sum(1 for patient in patients
               if (patient.get("sociocultural") or {}).get("displacement_status") is None)
    changed: Dict[str, int] = {}
    if filled:
        changed["a record that says it is not displaced"] = filled
    if left:
        changed["left empty, because the record speaks of a displacement"] = left
    return changed


def main() -> None:
    """Let every record say whether anybody moved the person it is about."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
