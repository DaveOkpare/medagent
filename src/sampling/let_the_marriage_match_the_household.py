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

Twenty-three run the other way: married, and living alone, or divorced, or widowed, or a single
mother, in their own household line. Three joined them later. "Single mother living with her three
children" is that household said outright, and a reading that looked for "single-parent" or
"raising children alone" did not see it. And two patients are filed as monogamous beside a
household of co-wives, which is the same contradiction in a field this corpus spells sixteen ways:
the household is again the fuller statement, and one of the two says "co-wife" in its own prose. "Lives alone" does not by itself unmarry someone -- people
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
MARRIED = "Married"
# `marital_status` is free text and the cohorts spell it sixteen ways, so the two states are read
# from what the spelling says rather than listed: three patients living with a wife were missed by
# a list because they are filed as "Single, never married" rather than "Single".
SAYS_UNPARTNERED = re.compile(r"\b(?:single|widow\w*|divorc\w*|separated)\b", re.I)
# "Single, never married" contains the word married, which is how three men living with their
# wives were read as partnered and left alone. What follows "never" is not a marriage.
SAYS_PARTNERED = re.compile(r"\bcohabit\w*\b|(?<!never )\bmarried\b", re.I)
# A household nobody shares with a partner, said outright.
RAISING_THEM_ALONE = re.compile(r"single-?parent|raising children alone"
                                r"|single (?:mother|father)", re.I)


def is_unpartnered(marital_status: str) -> bool:
    """Whether a marital status says the patient has no partner."""
    return bool(SAYS_UNPARTNERED.search(marital_status)
                and not SAYS_PARTNERED.search(marital_status))


def is_partnered(marital_status: str) -> bool:
    """Whether a marital status says the patient has one."""
    return bool(SAYS_PARTNERED.search(marital_status))
# Read one by one, because what a household says a patient is cannot be had from a pattern: these
# three say it outright, and the rest say it by who is and is not there.
WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE = {
    # Filed as married, and her own household line says she raises her three children alone.
    # Nothing in her chart, her timeline or her briefs names a husband, a partner, a separation
    # or a bereavement, and the corpus spells this household's status eight times over.
    "PT001371": "Single mother (never married)",
    # Filed as monogamous beside a household of co-wives. One of their records says "co-wife" in
    # as many words; neither says monogamous anywhere but the status field. The corpus writes
    # this household's status twenty-three times.
    "EV000226": "Married (polygamous household)",
    "EV000344": "Married (polygamous household)",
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
    # Four more whose household line says outright that they raise their children alone. Divorce
    # is the ordinary route to that household at these ages, and none of their records names a
    # spouse who has died.
    "PT000573": "Divorced",                      # raising children alone at 38
    "PT000594": "Divorced",                      # raising children alone at 49
    "PT000622": "Divorced",                      # raising children alone at 34
    "PT000667": "Divorced",                      # a man raising children alone at 36
    # Seventeen, out of school, helping at the family stall, and described by her own household as
    # one of several children in a polygamous household -- the daughter of the household rather
    # than a wife in it. Her occupation says the same thing.
    "EV000109": "Single (minor)",
}

# The other way round: where the marriage is the specific fact and the household line is the
# generic one. A second wife of eighty-two married decades ago, and "Nuclear family" is what a
# sampler writes when it has not been told about the other household. Keeping the marriage keeps
# a kind of family the cohort would otherwise hold seventeen of and describe none of.
THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES = {
    "EV000252": "Lives with her husband and two of her children, with her co-wife's household in "
                "the same compound",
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
    standing = str(patient.get("marital_status") or "")
    mrn = str(patient.get("mrn_no") or "")
    household = THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES.get(mrn)
    if household and (patient.get("sociocultural") or {}).get("household_structure") != household:
        patient.setdefault("sociocultural", {})["household_structure"] = household
        return {"a household described as the marriage describes it": 1}
    if is_unpartnered(standing) and lives_with_a_spouse(patient):
        patient["marital_status"] = MARRIED
        return {"married, as their household says": 1}
    instead = WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE.get(mrn)
    if instead and instead != standing and (is_partnered(standing) or mrn == "EV000109"):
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
