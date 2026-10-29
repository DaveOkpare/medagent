"""Let a school-age occupation belong to a school-age child.

Fourteen personas are recorded at work or at school at an age that allows neither. Eleven are
schoolchildren at an age no child is at school. A toddler of
seventeen months, three three-year-olds and three four-year-olds are "Secondary school student" or
"Primary school pupil", and three children of seven, nine and ten are in secondary school. Each of
the under-fives also records "No Formal Education" beside it, so the record contradicts itself in
two fields.

`audit_persona_realism` could not see any of them, because its occupation check carries an upper
bound and no lower one: a persona is faulted for being twenty with a child's occupation and never
for being one. The bounds this pass reads from are added there in the same change.

Each repair takes the phrase the corpus itself uses most at that age -- "None (toddler)" for a
child under three, "None (pre-school age)" between three and six, "Primary school pupil" from six
-- so nothing new enters the vocabulary. The occupation appears once per record, in the patients
file alone: no brief, seed, recap or note quotes any of the eleven.

Usage:
    python src/sampling/let_a_school_age_occupation_belong_to_a_school_age_child.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_OCCUPATION_IS = "occupation"


class AsTheOccupationFitsTheAge(NamedTuple):
    """One persona whose occupation puts a child at a school they are too young for."""

    mrn: str
    age: float
    was: str
    instead: str


AS_THE_OCCUPATION_FITS_THE_AGE: Dict[str, Tuple[AsTheOccupationFitsTheAge, ...]] = {
    "train": (
        AsTheOccupationFitsTheAge("PT000773", 1.42, "Secondary school student",
                                  "None (toddler)"),
        AsTheOccupationFitsTheAge("PT000521", 2, "Primary school pupil", "None (toddler)"),
        AsTheOccupationFitsTheAge("PT000607", 3, "Primary school pupil",
                                  "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT001015", 3, "Secondary school student",
                                  "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT001319", 3, "Primary school pupil",
                                  "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT000522", 4, "Primary school pupil",
                                  "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT000577", 4, "Primary school pupil",
                                  "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT001141", 4, "Secondary school student",
                                  "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT000617", 7,
                                  "Secondary school student, currently on modified school "
                                  "attendance",
                                  "Primary school pupil, currently on modified school attendance"),
        AsTheOccupationFitsTheAge("PT000555", 10, "Secondary school student",
                                  "Primary school pupil"),
        # A trade rather than a school, which the reading above had no word for. An apprenticeship
        # is ordinary from twelve in these settings and the corpus writes nine of them between
        # twelve and fourteen; at four and at nine it is not an occupation anyone can hold.
        AsTheOccupationFitsTheAge("PT001106", 4, "Apprentice tailor", "None (pre-school age)"),
        AsTheOccupationFitsTheAge("PT000554", 9, "Apprentice tailor", "Primary school pupil"),
        AsTheOccupationFitsTheAge("PT001345", 9, "Apprentice tailor", "Primary school pupil"),
    ),
    "eval": (
        AsTheOccupationFitsTheAge("EV000371", 9, "Secondary school student",
                                  "Primary school pupil"),
    ),
}


def fitted(patient: Dict[str, Any], row: AsTheOccupationFitsTheAge) -> bool:
    """Write one persona's occupation to one its own age allows, in place.

    Args:
        patient: The persona record.
        row: The age and the two occupations.

    Returns:
        Whether the occupation was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the persona is not the age measured, or holds neither occupation.
    """
    if abs(float(patient.get("age") or 0) - row.age) > 0.01:
        msg = f"{row.mrn} is {patient.get('age')}, not {row.age}"
        raise ValueError(msg)
    written = patient.get(WHERE_THE_OCCUPATION_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} works as {written!r}, not {row.was!r}"
        raise ValueError(msg)
    patient[WHERE_THE_OCCUPATION_IS] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Fit one cohort's school-age occupations to the ages of the children holding them.

    Raises:
        ValueError: If a measured persona is no longer in the cohort.
    """
    path = DATA_DIR / RECORD_FILES[cohort]
    patients: List[Dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    by_record = {one.get("mrn_no"): one for one in patients}
    counts: Dict[str, int] = {}
    for row in AS_THE_OCCUPATION_FITS_THE_AGE[cohort]:
        patient = by_record.get(row.mrn)
        if patient is None:
            msg = f"No persona {row.mrn}"
            raise ValueError(msg)
        if fitted(patient, row):
            counts[row.instead] = counts.get(row.instead, 0) + 1
    if counts and not dry_run:
        write(path, patients)
    return counts


def main() -> None:
    """Let every school-age occupation belong to a child of that school's age."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in RECORD_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
