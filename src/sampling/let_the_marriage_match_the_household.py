"""
Marries the patients whose own household says they live with a husband or a wife.

Eighteen patients are filed as single, widowed or divorced and described, in the same record, as
living with a spouse: a twenty-three-year-old "lives with husband, no children yet" and is single; a
fifty-eight-year-old "lives with husband and children" and is widowed; a forty-three-year-old
"lives with husband, newly married" and is widowed too.

The household prose is the better evidence. It is specific, it names the children, and it is what
the conversations are built from, while `marital_status` is one word from a sampled skeleton. No
note, no timeline and no brief anywhere in those eighteen records calls the patient unmarried, so
nothing contradicts the household. The marriage follows it.

Five more patients look like the same fault and are not. "Husband deceased" is what being widowed
means, and "recently separated from his wife" is what being separated means; a reading that counts
any mention of a spouse counts those too. So the household is read for who the patient lives with
now, not for whether a spouse is mentioned at all.

Remarriage after widowhood and after divorce is ordinary, and the one sixteen-year-old among them
living with a husband and a mother-in-law is describing early marriage, which the cohort's settings
genuinely contain. Neither is a reason to overwrite the household that records it.

Fourteen more run the other way: married, and living alone, or divorced, or widowed, or a single
mother, in their own household line. "Lives alone" does not by itself unmarry someone -- people
work away from home -- but in this corpus a married patient's household says who they live with,
so a married patient's household saying they live alone is the same contradiction read backwards.
What each one becomes is read from the household rather than from a rule: a woman estranged from
her adult children was married once, so she is divorced, not single, while a man described as a
recent graduate living alone never was.

Usage:
    python src/sampling/let_the_marriage_match_the_household.py [--dry-run]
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
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# Living with a spouse now, rather than mentioning one. "Husband deceased" and "separated from his
# wife" both name a spouse and both say the patient does not live with them.
LIVES_WITH_A_SPOUSE = re.compile(r"[Ll]ives with (?:her |his )?(?:husband|wife)\b"
                                 r"|[Ss]hares? a [\w ]+ with (?:her |his )(?:husband|wife)\b")
UNPARTNERED = ("Single", "Widowed", "Divorced", "Separated", "Single mother (never married)")
MARRIED = "Married"
PARTNERED = ("Married", "Cohabiting (unmarried partner)",
             "Married (polygamous household, two wives)")
# Read one by one, because what a household says a patient is cannot be had from a pattern: these
# three say it outright, and the rest say it by who is and is not there.
WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE = {
    "PT000516": "Divorced",                      # lives alone, divorced
    "PT000527": "Single",                        # estranged from family, no spouse named
    "PT000533": "Single",                        # a young professional living alone
    "PT000534": "Widowed",                       # her husband has died
    "PT000562": "Divorced",                      # estranged from her children, so married once
    "PT000565": "Single",                        # a recent graduate starting his career
    "PT000582": "Single",                        # lives alone, nobody else named
    "PT000599": "Single",                        # supported remotely by extended family
    "PT000645": "Divorced",                      # estranged from her two adult children
    "PT000659": "Single",                        # estranged from family, no spouse named
    "PT000664": "Single mother (never married)",  # a single mother with three children
    "PT000666": "Single",                        # lives alone, nobody else named
    "PT000678": "Divorced",                      # estranged from her children
    "PT000693": "Divorced",                      # lives alone, recently divorced
}


def lives_with_a_spouse(patient: Dict[str, Any]) -> bool:
    """Whether a patient's household says a husband or a wife lives there now.

    Args:
        patient: The patient, read for their household structure.

    Returns:
        Whether the household holds a spouse.
    """
    household = (patient.get("sociocultural") or {}).get("household_structure") or ""
    return bool(LIVES_WITH_A_SPOUSE.search(household))


def settled(patient: Dict[str, Any]) -> Dict[str, int]:
    """Marry one patient whose household says they are married, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many corrections were made.
    """
    standing = patient.get("marital_status")
    if standing in UNPARTNERED and lives_with_a_spouse(patient):
        patient["marital_status"] = MARRIED
        return {"married, as their household says": 1}
    instead = WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE.get(patient.get("mrn_no", ""))
    if instead and standing in PARTNERED:
        patient["marital_status"] = instead
        return {"unmarried, as their household says": 1}
    return {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Marry one cohort's patients whose households say they are married."""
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
    """Let every marriage match the household the record describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
