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

Thirty-six more say it in words that first reading did not look for: a household of lodgers, a
university hostel, a rented room, a boyfriend, or a line that calls the patient a widow. Half are
why: `let_a_serial_catastrophe_go_to_its_own_patient` drew seventy-five minted patients a household
of their own, and `the_household_suits` refused it only one of the two ways round -- an unpartnered
patient was never handed a spouse, and a married patient was handed a hostel. That guard now reads
both directions, so the class cannot be reopened by the next redraw.

Which side moves is read from the record, not from the cohort. In the train cohort the household is
a description -- 234 phrasings across 1,531 records, 42% of partnered patients' households naming
the spouse -- so the household is the fuller statement and the status follows it. In the eval cohort
it is a census bracket: 40 phrasings across 495 records, four of them covering half the cohort, and
only 6% naming a spouse. There the marriage is the specific fact and the bracket moves to another of
the cohort's own forty. Three records answer to their own evidence over either rule: an
eighty-four-year-old whose clinic note says in as many words that he lives alone, a woman whose
`health_decision_maker` is the spouse her household removed, and a man whose own segment presents an
intimate-partner-violence injury.

Four more look like the same fault and are not. "Shares a rented apartment with her husband" shares
a flat and names the husband in one breath, which is why the household is asked whether it names a
spouse before it is asked whether anybody shares it; a boyfriend beside a status of cohabiting is
that status said twice; and a married woman in a hostel "away from family" gives the reason herself.
A fifth, a man of forty-three living with roommates as a recent graduate, has a household wrong
about more than his marriage, and `let_a_household_suit_the_life_it_describes` reads it.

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

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# Living with a spouse now, rather than mentioning one. "Husband deceased" and "separated from his
# wife" both name a spouse and both say the patient does not live with them.
LIVES_WITH_A_SPOUSE = re.compile(r"[Ll]ives with (?:her |his )?(?:husband|wife)\b"
                                 r"|[Ss]hares? a [\w ]+ with (?:her |his )(?:husband|wife)\b")
MARRIED = "Married"
# The two eval brackets a marriage can move into: the one that names the co-wives and the one that
# names nobody in particular. Both are the cohort's own phrasings.
A_POLYGAMOUS_HOUSEHOLD = "Polygamous household, one of several wives/co-wives"
A_SHARED_HOUSEHOLD = "Lives with family in a shared household"

# What the reverse reading found, as the docstring sets it out. A re-run finds nothing.
HOUSEHOLDS_DENYING_A_PARTNER_THE_RECORD_IS_FILED_WITH = 36
# Minted beside a record of somebody else's by one of the dispersals, ten of them by the last.
OF_THOSE_ON_A_MINTED_RECORD = 11
OF_THOSE_WHERE_THE_STATUS_MOVES = 16
OF_THOSE_WHERE_THE_HOUSEHOLD_MOVES = 18
# The man of forty-three whose household is wrong about his age as well as his marriage, which
# `let_a_household_suit_the_life_it_describes` reads instead.
OF_THOSE_ANOTHER_PASS_READS = 1
# The married woman in a university hostel "away from family", which is the reason for both.
OF_THOSE_THE_HOUSEHOLD_EXPLAINS_ITSELF = 1
# How the two cohorts write a household, which is what decides which side moves.
PHRASINGS_THE_TRAIN_COHORT_USES = 234
PHRASINGS_THE_EVAL_COHORT_USES = 40
PERCENT_OF_PARTNERED_TRAIN_HOUSEHOLDS_NAMING_THE_SPOUSE = 42
PERCENT_OF_PARTNERED_EVAL_HOUSEHOLDS_NAMING_THE_SPOUSE = 6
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
# A household that says the patient has nobody to share it with: they are alone in it, they share
# it with lodgers rather than a family, they are called a widow in it, or they are raising their
# children by themselves. Read only after the household has been asked whether it names a spouse,
# because "Shares a rented apartment with her husband" shares a flat and names the husband in the
# same breath, and three records read that way were the whole of a first reading's over-report.
NOBODY_SHARES_IT = re.compile(r"[Ll]ives alone|[Ll]ives in a rented room alone"
                              r"|\broommates?\b|\bhostel\b|[Ww]idow(?:er)? living with", re.I)
# A partner the household names without a marriage. Cohabiting says the same thing, so only a
# status that claims a marriage disagrees with it.
AN_UNWED_PARTNER = re.compile(r"\bboyfriend\b|\bgirlfriend\b|unmarried couple", re.I)
IS_COHABITING = re.compile(r"cohabit", re.I)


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
    # Fifteen the reverse reading reaches: a household of lodgers, a hostel, a rented room, a
    # boyfriend or nobody at all, beside a status that says Married. Seven are the train cohort's
    # own and eight arrived with `let_a_serial_catastrophe_go_to_its_own_patient`, which drew each
    # minted patient a household through a guard that only refused the opposite mistake.
    "PT000509": "Single",                          # a rented room, alone, at 31
    "PT000514": "Cohabiting (unmarried partner)",  # lives with her boyfriend, no children yet
    "PT000546": "Single",                          # a university hostel at 24
    "PT000550": "Cohabiting (unmarried partner)",  # lives with girlfriend, unmarried couple
    "PT000597": "Single",                          # lives with a roommate at 35
    "PT000624": "Single",                          # roommates, a recent graduate at 32
    "PT000867": "Single",                          # a university hostel at 28
    "PT000650": "Cohabiting (unmarried partner)",  # lives with girlfriend, unmarried couple
    "PT001478": "Single",                          # a roommate, a young professional at 28
    "PT001489": "Cohabiting (unmarried partner)",  # her boyfriend, which her decision-maker allows
    "PT001520": "Single",                          # two roommates at 29
    "PT001521": "Single",                          # a rented apartment shared with two roommates
    "PT001493": "Widowed",                         # her household calls her a widow outright
    # Nothing in his record names a spouse, a child, a bereavement or a separation, so the status
    # that asserts least is the one the record supports.
    "PT001476": "Single",                          # lives alone at 59
    # Children who live elsewhere were born to somebody, so he was married once.
    "PT001486": "Divorced",                        # lives alone, children elsewhere, at 60
    # Eighty-four, filed as cohabiting, and his own clinic note says in as many words that he
    # lives alone. The note is the record's own statement and the status is the sampled one, so
    # the status follows. Widowed is what the cohort writes fifty-seven times and the only reading
    # that does not make a man of eighty-four one who never married.
    "EV000060": "Widowed",
}

# The other way round: where the marriage is the specific fact and the household line is the
# generic one. A second wife of eighty-two married decades ago, and "Nuclear family" is what a
# sampler writes when it has not been told about the other household. Keeping the marriage keeps
# a kind of family the cohort would otherwise hold seventeen of and describe none of.
#
# The eval cohort is this case throughout. It describes 495 households with 40 phrasings, four of
# which cover half the cohort, and only 6% of its partnered patients' households name the spouse at
# all -- against 234 phrasings and 42% in the train cohort. An eval household is a census bracket,
# then, not a description, so where a bracket and a marriage disagree the bracket is the coarser
# statement and it is the bracket that moves. Each one below moves to another of the cohort's own
# forty, chosen so that it no longer denies the partner the status names.
THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES = {
    "EV000252": "Lives with her husband and two of her children, with her co-wife's household in "
                "the same compound",
    # Four are filed as a second wife or in a polygamous household, which is the most specific
    # thing any of these records says about who lives there. The cohort writes this bracket nine
    # times already. EV000030 is breastfeeding an infant in her own chart, so the household she
    # needs is one with somebody else in it.
    "EV000030": A_POLYGAMOUS_HOUSEHOLD,
    "EV000122": A_POLYGAMOUS_HOUSEHOLD,
    "EV000124": A_POLYGAMOUS_HOUSEHOLD,
    "EV000333": A_POLYGAMOUS_HOUSEHOLD,
    # Twelve monogamous or cohabiting, none of whom has a child anywhere in their chart, so the
    # bracket that names a spouse and children would assert one. This is the cohort's commonest
    # bracket, and a spouse is family: it stops denying the marriage without inventing a child.
    "EV000008": A_SHARED_HOUSEHOLD,
    "EV000038": A_SHARED_HOUSEHOLD,
    "EV000051": A_SHARED_HOUSEHOLD,
    "EV000069": A_SHARED_HOUSEHOLD,
    "EV000094": A_SHARED_HOUSEHOLD,
    "EV000162": A_SHARED_HOUSEHOLD,
    "EV000178": A_SHARED_HOUSEHOLD,
    "EV000201": A_SHARED_HOUSEHOLD,
    "EV000223": A_SHARED_HOUSEHOLD,
    "EV000254": A_SHARED_HOUSEHOLD,
    "EV000302": A_SHARED_HOUSEHOLD,
    "EV000336": A_SHARED_HOUSEHOLD,
    # Two of the minted patients whose record asserts the partner twice over, so the household is
    # the single voice against two. PT001487 is married and her `health_decision_maker` is her
    # spouse; PT001526's own segment presents an intimate-partner-violence injury, which needs the
    # partner his household had removed. Both take a household of their own rather than the one
    # the record they were minted beside carries.
    "PT001487": "Lives with husband, no children yet",
    "PT001526": "Lives with his wife; children live abroad",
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


def the_household_denies_the_partner(patient: Dict[str, Any]) -> bool:
    """Whether a patient's household says nobody shares it with the partner they are filed with.

    This is `lives_with_a_spouse` read the other way about, and it is the reading the household
    redraw in `let_no_two_records_be_one_person` never took: a redraw was refused a household that
    gave an unpartnered patient a spouse, and allowed one that took a married patient's spouse
    away.

    Args:
        patient: The patient, read for their household and their marital status.

    Returns:
        Whether the two disagree about there being a partner at all.
    """
    standing = str(patient.get("marital_status") or "")
    if not is_partnered(standing) or lives_with_a_spouse(patient):
        return False
    household = (patient.get("sociocultural") or {}).get("household_structure") or ""
    if NOBODY_SHARES_IT.search(household) or RAISING_THEM_ALONE.search(household):
        return True
    return bool(AN_UNWED_PARTNER.search(household) and not IS_COHABITING.search(standing))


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
    patients = read(DATA_DIR / patients_file)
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
