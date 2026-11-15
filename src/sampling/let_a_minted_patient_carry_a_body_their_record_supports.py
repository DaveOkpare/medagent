"""
Settles the three fields `let_a_serial_catastrophe_go_to_its_own_patient` copied without their
evidence.

That pass minted seventy-five patients to take the surplus severe presentations off the records
carrying too many, and it built each one beside the record it took a conversation from: the same
age, the same sex, the same problem list, with a name, a household and a body of its own. Three of
those bodies and one of those names came out of it describing somebody the record cannot support.

Two are children whose weight is only safe to write on a chart that explains it. PT000292 is seven,
carries a cirrhosis and a chronic hepatitis B, and weighs 15.9 kg at 120.7 cm -- a body mass index
of 10.9, below the floor childhood growth allows -- and her own record is what makes that legal:
`test_no_child_is_off_the_growth_curve` lifts the floor from 11.5 to 10.0 for a child whose record
records a wasting, and hers does. PT001496 and PT001497 were minted beside her, with her age, her
sex and her two conditions, and with bodies a step along from hers: 16.3 kg at 121.3 cm and 16.7 kg
at 121.9 cm. Neither has a single visit, so neither record says anything about a wasting, and a
body mass index of 11.1 and 11.2 on a record that explains nothing is a child nobody has noticed is
starving.

So each takes a weight that clears the floor it is actually held to, at the index the corpus's own
next children up carry: 17.9 kg and 18.1 kg, for 12.2 against the 12.2 of an eight-year-old at
129.6 cm and the 12.6 of a six-year-old at 119.4 cm. Both are still markedly underweight, which is
what a child with chronic liver disease is, and neither figure is quoted anywhere: these two
records hold no visit, no chart and no conversation that mentions a weight at all. The heights
stand, both being within a centimetre of the median for seven.

One is a surname with its particle taken off. PT001503 is recorded as "Katleho Merwe". The corpus
writes that name five times as "van der Merwe" and three as "van Wyk", and `test_name_one_people`
refuses the bare form outright, because there is no Afrikaans surname Merwe -- the particle is part
of it. The name becomes "Katleho van der Merwe", and nothing quotes the old one: the surname
appears nowhere in this patient's conversations or visits, only the first name, three times.

Usage:
    python src/sampling/let_a_minted_patient_carry_a_body_their_record_supports.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
PATIENTS_FILE = "patients.json"

# What was measured, as the docstring sets it out. A re-run finds nothing.
BODIES_A_RECORD_CANNOT_SUPPORT = 2
NAMES_MISSING_A_PARTICLE = 1
# The index the two children now carry, which is the one the corpus's next children up carry.
AS_THE_CORPUS_WRITES_A_CHILD_THIS_THIN = 12.2


class AsTheBodyShouldRead(NamedTuple):
    """One minted child's weight, and the weight their own record can support."""

    mrn: str
    was: float
    instead: float
    because: str


AS_THE_BODY_SHOULD_READ: Tuple[AsTheBodyShouldRead, ...] = (
    AsTheBodyShouldRead("PT001496", 16.3, 17.9,
                        "minted beside PT000292, whose record records the wasting that makes a "
                        "body mass index of 10.9 legal, and holding no visit of her own"),
    AsTheBodyShouldRead("PT001497", 16.7, 18.1,
                        "the same, a step further along the bodies that pass drew"),
)


class AsTheNameShouldRead(NamedTuple):
    """One patient's name, and the name the people it is drawn from actually carry."""

    mrn: str
    was: str
    instead: str
    because: str


AS_THE_NAME_SHOULD_READ: Tuple[AsTheNameShouldRead, ...] = (
    AsTheNameShouldRead("PT001503", "Katleho Merwe", "Katleho van der Merwe",
                        "the corpus writes this surname five times with its particle and never "
                        "without it, and there is no Afrikaans surname Merwe"),
)


def the_body_settled(patient: Dict[str, Any], row: AsTheBodyShouldRead) -> bool:
    """Put one minted child's weight to the one their own record supports, in place.

    Args:
        patient: The patient, corrected in place.
        row: The reading by hand, naming the weight.

    Returns:
        Whether the weight changed.
    """
    if patient.get("weight_kg") != row.was:
        return False
    patient["weight_kg"] = row.instead
    return True


def the_name_settled(patient: Dict[str, Any], row: AsTheNameShouldRead) -> bool:
    """Put one patient's name to the form the people it is drawn from carry, in place.

    Args:
        patient: The patient, corrected in place.
        row: The reading by hand, naming the name.

    Returns:
        Whether the name changed.
    """
    if str(patient.get("name") or "") != row.was:
        return False
    patient["name"] = row.instead
    return True


def the_index_of(patient: Dict[str, Any]) -> float:
    """One patient's body mass index, from the height and weight their record states.

    Args:
        patient: The patient.

    Returns:
        The index, or `0.0` where the record states no height or no weight.
    """
    height, weight = patient.get("height_cm"), patient.get("weight_kg")
    if not height or not weight:
        return 0.0
    return float(weight) / ((float(height) / 100) ** 2)


def settled(dry_run: bool) -> Dict[str, int]:
    """Settle every minted body and name the record behind it cannot support.

    Args:
        dry_run: Whether to report without writing.

    Returns:
        How many bodies and names were settled.

    Raises:
        ValueError: If a row names a record the cohort no longer holds.
    """
    everyone = read(DATA_DIR / PATIENTS_FILE)
    people = {person["mrn_no"]: person for person in everyone}
    counted = {"a child's weight their own record supports": 0,
               "a surname written with the particle it is part of": 0}
    keys = list(counted)
    for rows, settle, key in ((AS_THE_BODY_SHOULD_READ, the_body_settled, keys[0]),
                              (AS_THE_NAME_SHOULD_READ, the_name_settled, keys[1])):
        for row in rows:
            patient = people.get(row.mrn)
            if patient is None:
                msg = f"No patient {row.mrn}"
                raise ValueError(msg)
            counted[key] += settle(patient, row)
    if any(counted.values()) and not dry_run:
        write(DATA_DIR / PATIENTS_FILE, everyone)
    return counted


def main() -> None:
    """Let a minted patient carry a body and a name their own record supports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(settled(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
