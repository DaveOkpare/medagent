"""
Settles the places where a patient's own biodata contradicts itself.

Five things, measured and read one at a time.

Twenty-eight eval patients live in an IDP or refugee camp settlement and have no displacement
status at all, which leaves a camp with nobody in it for a reason. Each now carries the reason its
own place and people supply, because displacement is not generic: Kikuyu, Luhya and Kalenjin
patients in Kisumu, Eldoret and Nakuru were displaced by the post-election violence of 2007 and
2008, which is exactly where and to whom it happened; Shona and Ndebele patients outside Mutare by
Cyclone Idai, which struck Manicaland; a Bangala patient in Mbandaka by the Congo River flood; an
Arab patient in Omdurman by the war that began in April 2023; Hausa traders in Port Harcourt by the
insurgency in the north-east they came south from; Igbo and Yoruba patients across southern Nigeria
by the Niger and Benue floods of 2022; an Acholi patient by the Lord's Resistance Army conflict, in
the words the main cohort already uses for it.

Four men are recorded as divorced or widowed while their household says they live with their wife.
The household is the fuller statement -- one of them has had a stroke and his wife assists him with
daily tasks -- so the marital status follows it.

Nine patients carry no pregnancy status field at all. The men get "Not applicable"; the women get
what their household implies, a history of pregnancy where children live with them and none where
they do not.

Eighteen eval patients speak for themselves, have primary schooling or none, work at trades with no
clinical content, and are recorded as familiar with clinical concepts. Health literacy is not
schooling and a market trader can know her own disease precisely, but familiarity with clinical
*concepts* is a claim about vocabulary that primary schooling and fish trading do not supply. Those
become medium, which also moves the eval cohort's literacy a little towards the main cohort's.

Five South Africans are recorded as Afrikaner, speaking only Afrikaans, under a name that is
Nguni or Sotho in both halves: Thabo Mthembu, Thabo Khumalo, Palesa Mthembu, Refilwe Ndlovu,
Nomvula Sekgobela. Their names are quoted through their own notes and briefs and the ethnicity is
quoted nowhere, so the people and the language follow the surname -- Mthembu, Ndlovu and Khumalo
to Zulu, Sekgobela to the Northern Sotho this corpus files its other five Sekgobelas under.

Only those five. South African names cross these pools constantly, in this corpus and in the
country: Desmond Ndlovu, Jacob Ngcobo and Thandiwe Mkhize are Zulu patients with English given
names, Refilwe van der Merwe is a Zulu woman with an Afrikaans surname, and a Coloured household
speaking Afrikaans is the norm rather than a contradiction. What cannot stand is a name that is
African in both halves beside an ethnicity and a language that are neither.

Checked and left alone, because the complaint does not survive the data. "Not applicable (child)"
and "Single (minor)" are the correct marital status for a child, not a marital status wrongly
assigned to one. EV000109 is seventeen and married as a second wife in a polygamous household,
which is not a contradiction but a fact about the region these records are set in, and erasing it
would remove something the dataset should be able to represent. Eight eval patients are Hausa,
Wolof or Dioula and Christian, and those minorities exist; flattening them would be the error.
"Informal / Quranic / Religious Education Only" is one enum value covering mission schooling as
well as Quranic, so a Catholic carrying it is the label's breadth and not the patient's
contradiction. And no patient has a prior pregnancy denied while children live in the house.

Usage:
    python src/sampling/let_the_biodata_agree_with_itself.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "patients.json", "eval": "patient_eval.json"}

# --- a camp with no displacement behind it
A_CAMP = re.compile(r"camp", re.I)
THE_POST_ELECTION_VIOLENCE = ("Displaced during the post-election violence of 2007-2008 and "
                              "resettled at a camp outside the town")
CYCLONE_IDAI = ("Displaced from Chimanimani by Cyclone Idai and resettled at a camp outside "
                "Mutare")
THE_NIGER_BENUE_FLOODS = ("Displaced by the Niger and Benue floods and housed at a camp while the "
                          "family compound is rebuilt")
THE_NORTH_EAST_INSURGENCY = ("Family came south from the north-east during the insurgency and "
                             "lives at a settlement on the edge of the city")
WHY_THE_CAMP: Dict[str, str] = {
    # Rift Valley and lakeside Kenya, where the 2007-2008 displacement happened and to whom.
    "EV000090": THE_POST_ELECTION_VIOLENCE,
    "EV000146": THE_POST_ELECTION_VIOLENCE,
    "EV000329": THE_POST_ELECTION_VIOLENCE,
    # Manicaland, which the cyclone struck.
    "EV000198": CYCLONE_IDAI,
    "EV000251": CYCLONE_IDAI,
    # Southern Nigeria, flooded along both rivers.
    "EV000047": THE_NIGER_BENUE_FLOODS,
    "EV000061": THE_NIGER_BENUE_FLOODS,
    "EV000095": THE_NIGER_BENUE_FLOODS,
    "EV000168": THE_NIGER_BENUE_FLOODS,
    "EV000366": THE_NIGER_BENUE_FLOODS,
    # An Igbo trading family in Jos, where the displacement is communal rather than climatic.
    "EV000076": ("Displaced within Plateau State by communal violence and living at a settlement "
                 "on the edge of Jos"),
    # Hausa households in Port Harcourt, who came south from the insurgency.
    "EV000186": THE_NORTH_EAST_INSURGENCY,
    "EV000367": THE_NORTH_EAST_INSURGENCY,
    "EV000368": THE_NORTH_EAST_INSURGENCY,
    "EV000369": THE_NORTH_EAST_INSURGENCY,
    # Ghana's coast, where tidal surge and erosion take whole communities.
    "EV000042": ("Displaced by tidal flooding and coastal erosion and housed at a resettlement "
                 "camp near Takoradi"),
    "EV000164": ("Displaced by tidal flooding and coastal erosion and housed at a resettlement "
                 "camp near Tema"),
    "EV000349": ("Displaced by tidal flooding and coastal erosion and housed at a resettlement "
                 "camp near Cape Coast"),
    # Northern Uganda's long conflict, in the words the main cohort already uses.
    "EV000069": ("Family was displaced during the Lord's Resistance Army conflict and has not "
                 "returned to the village"),
    # Lake Victoria's rising water, which is what displaces people in the south.
    "EV000337": ("Displaced by the rise of Lake Victoria and living at a camp since the shoreline "
                 "homes flooded"),
    "EV000341": ("Displaced by the rise of Lake Victoria and living at a camp since the shoreline "
                 "homes flooded"),
    # The Ouémé valley floods.
    "EV000289": ("Displaced by the annual flooding of the valley and housed at a camp outside "
                 "Parakou"),
    # Relocated out of an informal settlement built on unsafe ground.
    "EV000290": ("Relocated from an informal settlement condemned as unsafe and housed at a "
                 "resettlement site"),
    # The Congo River flood at Mbandaka.
    "EV000297": ("Displaced by the Congo River flood and living at a camp since the quarter went "
                 "under water"),
    # The war that began in April 2023.
    "EV000314": ("Displaced within the city by the fighting that began in April 2023 and sheltering "
                 "at a camp"),
    # The post-election crisis.
    "EV000324": ("Displaced during the post-election crisis and resettled at a camp outside "
                 "Yamoussoukro"),
    # The KwaZulu-Natal floods, and the move to the platinum belt for work afterwards.
    "EV000336": ("Displaced by the KwaZulu-Natal floods and living at a settlement near the mine "
                 "where work was found"),
    # The Chad floods, which took Moyen-Chari.
    "EV000338": ("Displaced by the flooding of Moyen-Chari and housed at a camp outside Sarh"),
}

# --- a marital status the household contradicts
LIVES_WITH_A_SPOUSE = re.compile(r"lives with (?:his|her) (?:wife|husband|spouse)", re.I)
NO_LONGER_MARRIED = re.compile(r"divorced|widow", re.I)
MARRIED = "Married"

# --- a pregnancy status nobody recorded
NOT_APPLICABLE = "Not applicable"
A_PREGNANCY_BEHIND_HER = "History of prior pregnancy (not currently pregnant or breastfeeding)"
NO_PREGNANCY_AT_ALL = "No current or prior pregnancy"
CHILDREN_IN_THE_HOUSE = re.compile(r"\bchildren\b|\bchild\b|\bson\b|\bsons\b|\bdaughter|\binfant\b|"
                                   r"\bbaby\b", re.I)
A_WOMAN = "F"

# --- a household the patient is too old to be in
# Nobody of seventy-two lives with their own parents. The household is kept when a record is split
# or redrawn, and the age is not, so the two can part company.
A_HOUSEHOLD_OF_THE_OLDER_GENERATION = re.compile(r"own parents|parents.in.law|in-laws", re.I)
NOBODY_THIS_OLD_LIVES_WITH_THEIR_PARENTS = 70.0
A_HOUSEHOLD_THAT_SUITS_GREAT_AGE = ("Multigenerational extended family household, lives with "
                                    "adult children and grandchildren")
# And the same parting read the other way: a child in student lodgings. One twelve-year-old in
# primary six "lives in university hostel", whose mother presents for him from a homestead.
A_HOUSEHOLD_OF_A_STUDENT = re.compile(r"university hostel|student hostel|hall of residence", re.I)
NOBODY_THIS_YOUNG_LIVES_IN_STUDENT_LODGINGS = 18.0
A_HOUSEHOLD_THAT_SUITS_A_SCHOOLCHILD = "Lives with parents"

# --- clinical vocabulary nothing in the record supplies
FAMILIAR_WITH_CLINICAL_CONCEPTS = "High Health Literacy (Familiar with clinical concepts)"
MEDIUM_LITERACY = "Medium Health Literacy"
LITTLE_OR_NO_SCHOOLING = re.compile(r"No Formal Education|Primary Education", re.I)
SPEAKS_FOR_THEMSELVES = re.compile(r"self", re.I)
# Work that supplies a clinical vocabulary, or study that is heading towards one.
CLINICAL_WORK = re.compile(r"nurse|midwife|doctor|clinic|health worker|pharmac|laborator|"
                           r"communit[y]? health|teacher|chemist|medical|student", re.I)
# Below this age the literacy recorded is the literacy of whoever speaks for the patient.
SPEAKS_FOR_THEMSELVES_FROM_YEARS = 18.0

# A surname and the people it comes from, for the five whose ethnicity names another.
AS_THE_SURNAME_NAMES_ITS_PEOPLE = {"Mthembu": ("Zulu", ("Zulu",)),
                                   "Ndlovu": ("Zulu", ("Zulu",)),
                                   "Khumalo": ("Zulu", ("Zulu",)),
                                   "Sekgobela": ("Northern Sotho", ("Northern Sotho",))}
# The ethnicity the corpus writes two ways, and whose name these five do not carry.
AN_AFRIKANER = ("Afrikaner", "South African (Afrikaner)")
WHOSE_NAME_IS_NOT_THE_PEOPLE_RECORDED = ("PT000569", "PT000570", "PT000584", "PT000968",
                                         "EV000253")


def _society(patient: Dict[str, Any]) -> Dict[str, Any]:
    """The patient's sociocultural block, which several of these fields live in."""
    return patient.get("sociocultural") or {}


def displacement_given_to(patient: Dict[str, Any]) -> bool:
    """Gives a camp resident the displacement their own place and people supply.

    Args:
        patient: The patient, changed in place.

    Returns:
        Whether anything changed.
    """
    society = _society(patient)
    if not A_CAMP.search(str(society.get("residence_type") or "")):
        return False
    if society.get("displacement_status"):
        return False
    why = WHY_THE_CAMP.get(str(patient.get("mrn_no") or ""))
    if why is None:
        return False
    society["displacement_status"] = why
    return True


def the_marital_status_the_household_implies(patient: Dict[str, Any]) -> bool:
    """Lets a marital status follow the household that contradicts it.

    Args:
        patient: The patient, changed in place.

    Returns:
        Whether anything changed.
    """
    marital = str(patient.get("marital_status") or "")
    household = str(_society(patient).get("household_structure") or "")
    if not NO_LONGER_MARRIED.search(marital) or not LIVES_WITH_A_SPOUSE.search(household):
        return False
    patient["marital_status"] = MARRIED
    return True


def the_pregnancy_status_for(patient: Dict[str, Any]) -> bool:
    """Records a pregnancy status where the record holds no such field.

    Args:
        patient: The patient, changed in place.

    Returns:
        Whether anything changed.
    """
    if patient.get("pregnancy_status"):
        return False
    if str(patient.get("sex") or "").upper() != A_WOMAN:
        patient["pregnancy_status"] = NOT_APPLICABLE
        return True
    household = str(_society(patient).get("household_structure") or "")
    patient["pregnancy_status"] = (A_PREGNANCY_BEHIND_HER
                                   if CHILDREN_IN_THE_HOUSE.search(household)
                                   else NO_PREGNANCY_AT_ALL)
    return True


def the_literacy_the_record_supports(patient: Dict[str, Any]) -> bool:
    """Lowers a claim of clinical vocabulary that nothing in the record supplies.

    Args:
        patient: The patient, changed in place.

    Returns:
        Whether anything changed.
    """
    if str(patient.get("health_literacy") or "") != FAMILIAR_WITH_CLINICAL_CONCEPTS:
        return False
    if float(patient.get("age") or 0) < SPEAKS_FOR_THEMSELVES_FROM_YEARS:
        return False
    if not SPEAKS_FOR_THEMSELVES.search(str(patient.get("consultation_type") or "")):
        return False
    if not LITTLE_OR_NO_SCHOOLING.search(str(_society(patient).get("education_level") or "")):
        return False
    if CLINICAL_WORK.search(str(patient.get("occupation") or "")):
        return False
    patient["health_literacy"] = MEDIUM_LITERACY
    return True


def the_household_their_age_allows(patient: Dict[str, Any]) -> bool:
    """Gives a patient a household their age allows.

    Args:
        patient: The patient, changed in place.

    Returns:
        Whether anything changed.
    """
    society = _society(patient)
    household = str(society.get("household_structure") or "")
    years = float(patient.get("age") or 0)
    if (years < NOBODY_THIS_YOUNG_LIVES_IN_STUDENT_LODGINGS
            and A_HOUSEHOLD_OF_A_STUDENT.search(household)):
        society["household_structure"] = A_HOUSEHOLD_THAT_SUITS_A_SCHOOLCHILD
        return True
    if years <= NOBODY_THIS_OLD_LIVES_WITH_THEIR_PARENTS:
        return False
    if not A_HOUSEHOLD_OF_THE_OLDER_GENERATION.search(household):
        return False
    society["household_structure"] = A_HOUSEHOLD_THAT_SUITS_GREAT_AGE
    return True


def the_people_their_name_belongs_to(patient: Dict[str, Any]) -> bool:
    """Brings an Afrikaner ethnicity to the people the patient's own surname names.

    The name is quoted through the notes and the briefs and the ethnicity is quoted nowhere, so
    the name is the half that stays.

    Args:
        patient: The patient, changed in place.

    Returns:
        Whether anything changed.
    """
    if patient["mrn_no"] not in WHOSE_NAME_IS_NOT_THE_PEOPLE_RECORDED:
        return False
    society = _society(patient)
    if str(society.get("ethnicity") or "") not in AN_AFRIKANER:
        return False
    people, spoken = AS_THE_SURNAME_NAMES_ITS_PEOPLE[str(patient["name"]).split()[-1]]
    society["ethnicity"] = people
    patient["language"] = list(spoken)
    return True


def settled_for(patient: Dict[str, Any]) -> Counter:
    """Settles every place one patient's biodata contradicts itself.

    Args:
        patient: The patient, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for settles, what in ((displacement_given_to, "a camp given the displacement behind it"),
                          (the_marital_status_the_household_implies,
                           "a marital status brought to the household"),
                          (the_pregnancy_status_for, "a pregnancy status nobody had recorded"),
                          (the_literacy_the_record_supports,
                           "clinical vocabulary nothing in the record supplies"),
                          (the_household_their_age_allows,
                           "a household the patient's years do not allow"),
                          (the_people_their_name_belongs_to,
                           "an ethnicity brought to the people the name names")):
        if settles(patient):
            changed[what] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settles one cohort's biodata against itself.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(settled_for(patient))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Let every patient's biodata agree with itself."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
