"""
Makes a record state one age for its patient, in one way.

Two faults, both in the patient's own header rather than in anything clinical.

Three hundred and thirty-seven evaluation records write a whole age as a decimal -- `66.0` for a
sixty-six-year-old -- while the training cohort writes `66`. Nineteen records in each cohort hold a
genuine decimal, because an age of 0.08 years is a month-old baby and there is no other way to say
it, so the rule is not "write every age as a whole number" but "write a whole number as one". A
reader comparing the two cohorts should not be able to tell them apart by their punctuation, and a
model fitted on `66` should not meet `66.0` at evaluation.

Five records give the patient's age twice and disagree with themselves. The header says sixteen and
the proxy line says "Mother presenting concerns for her 12-year-old son"; the header says
seventy-four and the proxy line says "his 77-year-old father". The header is what everything else
is worked out from -- a drug dose, a growth centile, whether a screening test applies at all -- so
the header is what the prose is put to, not the other way about.

Usage:
    python src/sampling/let_the_record_agree_on_the_patients_age.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# How the proxy line gives an age, and the relations a proxy speaks for. The patient is the one
# being spoken for, so the age in this line is the patient's however the line words it.
A_PROXY_GIVES_AN_AGE = re.compile(
    r"\b(\d{1,3})(\s*[-‐‑‒–—]?\s*year\s*"
    r"[-‐‑‒–—]?\s*old\s+)"
    r"(son|daughter|child|father|mother|husband|wife|brother|sister|grandmother|grandfather|"
    r"grandson|granddaughter|parent|patient)\b", re.I)
# How far the two may differ before one of them is wrong. A proxy rounds, and a record that says
# sixteen where the header says sixteen and a half is not disagreeing with itself.
THEY_AGREE_WITHIN_YEARS = 1.0
WHERE_A_PROXY_SPEAKS = "proxy_details"
AN_AGE_IS_CALLED = "age"


def as_a_record_writes_it(age: Any) -> Any:
    """One age written the way a record should write it.

    Args:
        age: The age as the record holds it.

    Returns:
        A whole age as a whole number, a genuine decimal untouched, anything else as it came.
    """
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        return age
    return int(age) if float(age).is_integer() else age


def the_age_a_proxy_gives(patient: Dict[str, Any]) -> Optional[int]:
    """The age the proxy line states, where it states one.

    Args:
        patient: The patient.

    Returns:
        The age in years, or `None` where the proxy line gives none.
    """
    found = A_PROXY_GIVES_AN_AGE.search(str(patient.get(WHERE_A_PROXY_SPEAKS) or ""))
    return int(found.group(1)) if found else None


def disagrees_with_its_header(patient: Dict[str, Any]) -> bool:
    """Whether a record states the patient's age twice and the two do not agree.

    Args:
        patient: The patient.

    Returns:
        Whether the proxy line and the header are more than a year apart.
    """
    given = the_age_a_proxy_gives(patient)
    held = patient.get(AN_AGE_IS_CALLED)
    if given is None or not isinstance(held, (int, float)) or isinstance(held, bool):
        return False
    return abs(given - float(held)) > THEY_AGREE_WITHIN_YEARS


def with_the_proxy_agreeing(patient: Dict[str, Any]) -> str:
    """The proxy line with the age put to the one the header holds.

    Args:
        patient: The patient, whose header age is the one kept.

    Returns:
        The proxy line.
    """
    held = round(float(patient.get(AN_AGE_IS_CALLED) or 0))
    return A_PROXY_GIVES_AN_AGE.sub(
        lambda found: f"{held}{found.group(2)}{found.group(3)}",
        str(patient.get(WHERE_A_PROXY_SPEAKS) or ""), count=1)


def settled(patient: Dict[str, Any]) -> Dict[str, int]:
    """Make one record state one age in one way, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many corrections it took, by kind.
    """
    counted = {"ages written as whole numbers": 0, "proxy lines put to the header": 0}
    written = as_a_record_writes_it(patient.get(AN_AGE_IS_CALLED))
    if type(written) is not type(patient.get(AN_AGE_IS_CALLED)):
        patient[AN_AGE_IS_CALLED] = written
        counted["ages written as whole numbers"] = 1
    if disagrees_with_its_header(patient):
        patient[WHERE_A_PROXY_SPEAKS] = with_the_proxy_agreeing(patient)
        counted["proxy lines put to the header"] = 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's records agree with themselves about their patients' ages."""
    patients_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
    return counted


def main() -> None:
    """Let every record state one age for its patient, in one way."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
