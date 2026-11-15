"""
Takes off three records a household that names a life the record itself denies.

`let_no_two_records_be_one_person` redraws a household when a dispersal has made a sibling of its
source, and it asks two things of the phrasing it picks: that it does not give an unpartnered
patient a spouse, and that `check_household_age` allows it. Neither question reaches a household
that names what the patient does for a living or how old they are in any other way, and three
redraws walked through the gap.

A seven-year-old heads a household. PT001496 was minted beside PT000292, a child of seven with
cirrhosis and chronic hepatitis B, and drew "Head of household, several dependents" -- a bracket the
cohorts write fifty-six times and whose next youngest holder is nineteen. `check_household_age`
does not see it, because it reads a household for a spouse and this one names none. She takes a
household twenty-six records carry, six of them children between five and nine, which also keeps
the parents her `health_decision_maker` and her `consultation_type` both already assume are there.

A tour guide shares a room with students. PT001508 is twenty-seven and guides tours, and his
household says he shares a hostel room "with two other students". The household is possible for
somebody; it is not possible for him, and his own occupation is what says so.

A recent graduate is forty-three. PT001484 draws "Lives with roommates, recent graduate", which
`let_the_marriage_match_the_household` also reaches by the other route, since he is filed as
married. The age is the stronger reading of the two: a household can be wrong about a marriage and
right about everything else, while this one is wrong about the decade he is in. He is read here
instead, and the marriage pass says so.

Each takes a phrasing the corpus already writes for somebody of their sex within a dozen years of
their age, which is the pool the redraw itself draws from, and none is the phrasing their own
sibling records carry. No conversation, note or brief in the three records quotes a household
phrasing, so nothing follows these but the field.

Usage:
    python src/sampling/let_a_household_suit_the_life_it_describes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.presentation_axes import WorkLife, work_life_of

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# A household that puts the patient at the head of it, with people depending on them.
HEADS_THE_HOUSEHOLD = re.compile(r"[Hh]ead of household", re.I)
# A household described by somebody's schooling: a hostel, a room of students, a new graduate.
A_STUDENT_HOUSEHOLD = re.compile(r"\bstudents?\b|\bhostel\b|recent graduate", re.I)
# The youngest the corpus lets anybody head a household, which is the age of the youngest of the
# fifty-two who do.
NOBODY_HEADS_A_HOUSEHOLD_UNDER = 19
# How long after leaving one a graduation is still recent. Six records call somebody a recent
# graduate, and apart from the forty-three-year-old below they run from twenty-two to thirty-two.
A_GRADUATION_IS_RECENT_UNTIL = 34

HOUSEHOLDS_NAMING_A_LIFE_THE_RECORD_DENIES = 3
OF_THOSE_THE_MARRIAGE_PASS_ALSO_REACHES = 1


class AsTheHouseholdShouldRead(NamedTuple):
    """One record whose household describes a life its own fields deny."""

    mrn: str
    cohort: str
    was: str
    instead: str


# Each `instead` is a phrasing the corpus already writes for somebody of that sex and near that
# age, and none of them is a phrasing the record's own siblings carry.
AS_THE_HOUSEHOLD_SHOULD_READ: Tuple[AsTheHouseholdShouldRead, ...] = (
    AsTheHouseholdShouldRead("PT001496", "train", "Head of household, several dependents",
                             "Lives with parents and two siblings"),
    AsTheHouseholdShouldRead("PT001508", "train",
                             "Shares a room in a hostel with two other students",
                             "Lives alone, young professional"),
    AsTheHouseholdShouldRead("PT001484", "train", "Lives with roommates, recent graduate",
                             "Lives with wife and two children"),
)


def the_household_names_a_life_the_record_denies(patient: Dict[str, Any]) -> Optional[str]:
    """What a patient's household claims about their life that their own fields refuse.

    Args:
        patient: The patient, read for their household, their age and their occupation.

    Returns:
        What the household gets wrong, or `None` where it says nothing the record denies.
    """
    household = str((patient.get("sociocultural") or {}).get("household_structure") or "")
    age = float(patient.get("age") or 0)
    if HEADS_THE_HOUSEHOLD.search(household) and age < NOBODY_HEADS_A_HOUSEHOLD_UNDER:
        return f"a household headed by a child of {age:g}"
    if not A_STUDENT_HOUSEHOLD.search(household):
        return None
    if work_life_of(str(patient.get("occupation") or ""), age) is WorkLife.SCHOOL:
        return None
    if age >= A_GRADUATION_IS_RECENT_UNTIL:
        return f"a student's household on a working life of {age:g}"
    return None


def the_household_settled(patient: Dict[str, Any], row: AsTheHouseholdShouldRead) -> bool:
    """Write one record's household to the one its own life supports, in place.

    Args:
        patient: The patient, corrected in place.
        row: The household it has and the household it should read.

    Returns:
        Whether the household was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the record holds neither household.
    """
    culture = patient.setdefault("sociocultural", {})
    standing = str(culture.get("household_structure") or "")
    if standing == row.instead:
        return False
    if standing != row.was:
        msg = f"{row.mrn}: household reads {standing!r}, not the one measured or the one settled"
        raise ValueError(msg)
    culture["household_structure"] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's households to the lives their records describe."""
    path = DATA_DIR / COHORT_FILES[cohort]
    patients = read(path)
    by_mrn = {str(patient.get("mrn_no")): patient for patient in patients}
    settled = 0
    for row in AS_THE_HOUSEHOLD_SHOULD_READ:
        if row.cohort != cohort:
            continue
        settled += the_household_settled(by_mrn[row.mrn], row)
    if settled and not dry_run:
        write(path, patients)
    return {"a household the record's own life supports": settled} if settled else {}


def main() -> None:
    """Let every household describe a life the record it sits in can hold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
