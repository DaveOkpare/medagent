"""
Coherence corrections for patient biodata: fields that were sampled independently of
each other (the eval cohort's sociocultural block) are brought back into agreement with
the patient's age, sex, and marital status, and a handful of individually reviewed
patients get the background diagnosis or consultation arrangement that fits them.

Every rule changes a field only when it contradicts the rest of the record (a man listed
as one of several co-wives, a two-year-old "primary school pupil", a university education
for an infant), and always to the nearest coherent value rather than a fresh draw.
"""

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.naming_cultures import THE_TONGUE_OF

INFANT_MAX_AGE = 2
PRESCHOOL_MAX_AGE = 5
PRIMARY_SCHOOL_MAX_AGE = 12
MINOR_MAX_AGE = 17
ADULT_AGE = 18
TERTIARY_MIN_AGE = 19
VOCATIONAL_MIN_AGE = 16
ADULT_CHILDREN_CAREGIVER_MIN_AGE = 50
YOUNG_WIDOWHOOD_MAX_AGE = 25
MONTHS_PER_YEAR = 12
WEEKS_PER_YEAR = 52

_CHILD_HOUSEHOLDS = frozenset({
    "Nuclear family, lives with both parents and siblings", "Single-parent household, mother-headed",
    "Single-parent household, father-headed", "Lives with grandparents while parents work in the city",
    "Multigenerational extended family household", "One of several children in a polygamous household",
})
_ADULT_TO_CHILD_HOUSEHOLD = {
    "Nuclear family, lives with spouse and children": "Nuclear family, lives with both parents and siblings",
    "Single-parent household, raising children alone": "Single-parent household, mother-headed",
    "Polygamous household, one of several wives/co-wives": "One of several children in a polygamous household",
}
_CHILD_FALLBACK_HOUSEHOLD = "Multigenerational extended family household"
_PARTNERED_STATUSES = frozenset({"Married (monogamous)", "Cohabiting, not formally married", "Married (polygamous, second wife)",
                                 "Married (polygamous household)"})
_SCHOOL_TEACHER_OCCUPATIONS = frozenset({"Primary school teacher", "Retired teacher"})
_SKILLED_TRADE_OCCUPATIONS = frozenset({"Electrician", "Mechanic", "Nurse aide"})
_OFFICE_OCCUPATIONS = frozenset({"Civil servant (local government office)", "Retired civil servant"})
# Work inside a bank is clerical work: a teller counts and reconciles, an officer reads and writes
# the forms, and nobody is hired to either without finishing school. Twelve of these are on record
# with primary or no formal education, two of them as managers. Matched inside the occupation,
# because the field carries a workplace and a tense with it: "Retired bank teller".
_BANK_WORK = re.compile(r"\bbank(?:ing)?\b", re.I)
_LOW_EDUCATION = frozenset({"No Formal Education", "Informal / Quranic / Religious Education Only", "Primary Education"})
_TERTIARY = "Tertiary Education (University / Polytechnic)"
# Occupations nobody holds without finishing a post-secondary qualification. Matched inside the
# occupation rather than against the whole of it, because the field carries a workplace with it:
# "Nurse at a regional hospital", "Retired pharmacist", "University student (studying pharmacy)".
# A nurse aide is a skilled trade and is tested for first, so this does not reach her.
# The list reached the clinical and the classical professions and stopped short of the ones a
# screen is the workplace for. Seven adults were on record holding one of those with no formal or
# only primary education -- a software developer, two data analysts, an IT consultant, an IT
# support technician, a flight attendant and a law student -- and the occupation is quoted in their
# notes and briefs while the schooling is asserted nowhere, so the schooling is the side that moves.
_QUALIFIED_PROFESSIONS = re.compile(
    r"\b(?:nurse|midwife|pharmacist|doctor|physician|clinical officer|laborator\w+ scientist|"
    r"physiotherapist|dentist|accountant|engineer|lawyer|architect|veterinar\w+|teacher|"
    r"software (?:developer|engineer)|programmer|data (?:analyst|scientist)|statistician|"
    r"IT consultant)\b", re.I)
# An assistant to a profession is not the profession: a veterinary assistant and a nurse aide are
# trained, not qualified, so a certificate is the right level for them where a degree is the right
# level for the vet and the nurse.
# A junior is the same shape as an assistant: a trainee in the profession rather than a member of
# it. An eighteen-year-old junior software developer came through a technical route, not a degree,
# and reading them as a graduate would be the age gate and the occupation rule contradicting each
# other -- `education_for_occupation` is asked without the gates by the corpus-wide invariant, so
# whatever it returns has to be a level the patient could actually hold.
_A_CERTIFICATE_IS_ENOUGH = re.compile(r"\b(?:aide|assistant|attendant|orderly|junior)\b", re.I)
# Two floors rather than two jumps. Sitting in a lecture hall says secondary is finished, not that a
# degree is: eleven of the corpus's own university students are recorded at secondary and that is
# right, so the rule raises only the ones below it. A technician and a cabin crew member hold a
# technical qualification, which is the certificate the house already reasons about for an aide.
_NEEDS_AT_LEAST_SECONDARY = re.compile(r"\b(?:university|polytechnic) student\b", re.I)
_NEEDS_AT_LEAST_A_CERTIFICATE = re.compile(r"\bIT (?:support|technician)\b|\bflight attendant\b|"
                                           r"\bcabin crew\b", re.I)
_AT_MOST_SECONDARY = _LOW_EDUCATION | {"Secondary Education"}
# Work or study nobody is doing while still at school. An apprenticeship is not on the list: an
# apprentice tailor of fifteen is ordinary across the region, and reading one as a schoolboy would
# take thirteen of them out of the cohort.
_NEEDS_TO_HAVE_LEFT_SCHOOL = re.compile(
    r"\buniversity\b|\bpolytechnic\b|graduate trainee|\bofficer\b|"
    r"\bmanager\b|\bexecutive\b|\bemployed\b", re.I)


# ==========================================================================
# INDIVIDUAL FIELDS
# ==========================================================================

def coherent_occupation(age: float, sex: str, occupation: str) -> str:
    """The occupation a patient of this age and sex could hold, keeping the current one when it fits.

    Args:
        age: Age in years.
        sex: 'M' or 'F'.
        occupation: The stored occupation.

    Returns:
        A coherent occupation.
    """
    if age < INFANT_MAX_AGE:
        return "Not applicable (infant)"
    if age <= PRESCHOOL_MAX_AGE:
        return "Not yet in school"
    if age <= PRIMARY_SCHOOL_MAX_AGE:
        return "Primary school pupil"
    if age <= MINOR_MAX_AGE and (occupation in ("Not yet in school", "Primary school pupil",
                                                "Not applicable (infant)")
                                 or _NEEDS_TO_HAVE_LEFT_SCHOOL.search(occupation)):
        # A thirteen-year-old is not a university student, and a fourteen-year-old is not reading
        # for a nursing degree, whichever way the occupation was drawn.
        return "Secondary school student"
    if sex == "F" and occupation == "Fisherman":
        return "Fish trader (fishmonger)"
    return occupation


def coherent_marital_status(age: float, sex: str, marital_status: str, pregnancy_status: Optional[str]) -> str:
    """The marital status consistent with age and sex, keeping the current one when it fits.

    Args:
        age: Age in years.
        sex: 'M' or 'F'.
        marital_status: The stored marital status.
        pregnancy_status: The stored pregnancy status.

    Returns:
        A coherent marital status.
    """
    if age <= MINOR_MAX_AGE:
        early_marriage = marital_status.startswith("Married") and pregnancy_status and pregnancy_status.startswith("Currently")
        return marital_status if early_marriage else "Single (minor)"
    if marital_status in ("Single (minor)", "Not applicable (child)", "Not applicable (infant)"):
        # Whatever a grown woman's record was drawn as, she is not a child.
        return "Single, never married"
    if sex == "M" and marital_status == "Married (polygamous, second wife)":
        return "Married (polygamous household)"
    if marital_status == "Widowed" and age <= YOUNG_WIDOWHOOD_MAX_AGE and sex == "M":
        return "Single, never married"
    return marital_status


def coherent_household(age: float, sex: str, marital_status: str, household: str) -> str:
    """The household structure consistent with age, sex, and marital status.

    Args:
        age: Age in years.
        sex: 'M' or 'F'.
        marital_status: The already-corrected marital status.
        household: The stored household structure.

    Returns:
        A coherent household structure.
    """
    if age <= MINOR_MAX_AGE:
        return household if household in _CHILD_HOUSEHOLDS else _ADULT_TO_CHILD_HOUSEHOLD.get(household, _CHILD_FALLBACK_HOUSEHOLD)
    return _adult_household(age, sex, marital_status, household)


def _adult_household(age: float, sex: str, marital_status: str, household: str) -> str:
    partnered = marital_status in _PARTNERED_STATUSES
    if household == "Polygamous household, one of several wives/co-wives" and (sex == "M" or not partnered):
        return "Head of household, several dependents" if sex == "M" else _unpartnered_household(age, marital_status)
    if household == "Lives with adult children who help provide care" and age < ADULT_CHILDREN_CAREGIVER_MIN_AGE:
        return "Nuclear family, lives with spouse and children" if partnered else _unpartnered_household(age, marital_status)
    if household in ("Nuclear family, lives with spouse and children", "Single-parent household, raising children alone"):
        return "Nuclear family, lives with spouse and children" if partnered else _unpartnered_household(age, marital_status)
    if household in _CHILD_HOUSEHOLDS - {"Multigenerational extended family household"}:
        return "Multigenerational extended family household, lives with own parents/in-laws"
    return household


_NEVER_MARRIED_WITH_PARENTS_MAX_AGE = 35


def _unpartnered_household(age: float, marital_status: str) -> str:
    """Where an adult without a partner realistically lives."""
    if age >= ADULT_CHILDREN_CAREGIVER_MIN_AGE:
        return "Lives with adult children who help provide care"
    if marital_status == "Single, never married":
        if age < _NEVER_MARRIED_WITH_PARENTS_MAX_AGE:
            return "Multigenerational extended family household, lives with own parents/in-laws"
        return "Lives alone, supported remotely by extended family"
    return "Single-parent household, raising children alone"


def coherent_decision_maker(age: float, marital_status: str, decision_maker: str) -> str:
    """Who realistically decides on care for this patient.

    Args:
        age: Age in years.
        marital_status: The already-corrected marital status.
        decision_maker: The stored health decision maker.

    Returns:
        A coherent decision maker.
    """
    if age <= MINOR_MAX_AGE:
        return decision_maker if decision_maker in ("Parent or Family Elder", "Head of Household (not the patient)") else "Parent or Family Elder"
    if decision_maker == "Spouse / Partner" and marital_status not in _PARTNERED_STATUSES:
        return "Self"
    return decision_maker


def coherent_education(age: float, occupation: str, education: str) -> str:
    """The highest education a patient of this age and occupation could have completed.

    Args:
        age: Age in years.
        occupation: The already-corrected occupation.
        education: The stored education level.

    Returns:
        A coherent education level.
    """
    if age <= PRESCHOOL_MAX_AGE:
        return "No Formal Education"
    if age <= PRIMARY_SCHOOL_MAX_AGE:
        return "Primary Education"
    if age < TERTIARY_MIN_AGE and education == "Tertiary Education (University / Polytechnic)":
        return "Secondary Education"
    if age < VOCATIONAL_MIN_AGE and education == "Vocational / Technical Training":
        return "Secondary Education"
    qualified = education_for_occupation(occupation, education)
    if age < TERTIARY_MIN_AGE and qualified == "Tertiary Education (University / Polytechnic)":
        return "Secondary Education"
    if age < VOCATIONAL_MIN_AGE and qualified == "Vocational / Technical Training":
        return "Secondary Education"
    return qualified


def education_for_occupation(occupation: str, education: str) -> str:
    """The least education an occupation could have been reached with.

    Args:
        occupation: The patient's occupation.
        education: The education level on record.

    Returns:
        The level the occupation implies, or the one on record where it is already enough.
    """
    if occupation in _SCHOOL_TEACHER_OCCUPATIONS and education not in (_TERTIARY, "Vocational / Technical Training"):
        return _TERTIARY
    if occupation in _SKILLED_TRADE_OCCUPATIONS and education in _LOW_EDUCATION:
        return "Vocational / Technical Training"
    if occupation in _OFFICE_OCCUPATIONS and education in _LOW_EDUCATION:
        return "Secondary Education"
    if _NEEDS_AT_LEAST_SECONDARY.search(occupation) and education in _LOW_EDUCATION:
        return "Secondary Education"
    if _NEEDS_AT_LEAST_A_CERTIFICATE.search(occupation) and education in _LOW_EDUCATION:
        return "Vocational / Technical Training"
    if _BANK_WORK.search(occupation) and education in _LOW_EDUCATION:
        return "Secondary Education"
    if education not in _AT_MOST_SECONDARY or not _QUALIFIED_PROFESSIONS.search(occupation):
        return education
    return "Vocational / Technical Training" if _A_CERTIFICATE_IS_ENOUGH.search(occupation) else _TERTIARY


def proxy_description(patient: Dict[str, Any]) -> Optional[str]:
    """A natural description of who is chatting on the patient's behalf.

    Args:
        patient: One patient record (consultation type, age, sex already corrected).

    Returns:
        The proxy description, or `None` for a patient chatting for themselves.
    """
    consultation, sex, age = patient["consultation_type"], patient["sex"], float(patient["age"])
    child, parent = ("son", "father") if sex == "M" else ("daughter", "mother")
    descriptions = {
        "Mother / Father querying for her child": f"Parent presenting concerns for their {_child_age_phrase(age)} {child}",
        "Adult child querying for an elderly parent": f"Adult child presenting on behalf of their {int(age)}-year-old {parent}",
        "Younger sibling querying for an elderly sibling": f"Younger sibling presenting on behalf of their {int(age)}-year-old {'brother' if sex == 'M' else 'sister'}",
        "Friend, colleague or neighbor acting as a proxy": "Friend or neighbor presenting history on the patient's behalf",
    }
    return descriptions.get(consultation)


def _child_age_phrase(age: float) -> str:
    if age < 2 / MONTHS_PER_YEAR:
        return f"{max(1, round(age * WEEKS_PER_YEAR))}-week-old"
    if age < INFANT_MAX_AGE:
        return f"{max(1, round(age * MONTHS_PER_YEAR))}-month-old"
    return f"{int(age)}-year-old"


# ==========================================================================
# WHOLE RECORDS
# ==========================================================================

# A church founded by and for one people, recorded for a patient of another. The Celestial Church of
# Christ and the other Aladura churches are Yoruba foundations with a southern Nigerian membership,
# and the names these records carry are Igbo and Yoruba. Four fields describe one person; where three
# of them agree it is the fourth that was drawn independently of the rest.
_A_SOUTHERN_NIGERIAN_CHURCH = re.compile(r"celestial church of christ|cherubim and seraphim"
                                         r"|christ apostolic church|aladura", re.I)
_A_NORTHERN_NIGERIAN_PEOPLE = re.compile(r"^(?:hausa|kanuri|fulani|fulbe)$", re.I)
# Family names place a person, which is what the ethnicity should have said.
_SURNAMES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Igbo", ("okonkwo", "nnamdi", "okeke", "nwosu", "okafor", "chukwu", "nnaji", "obiora",
              "ibe", "eze", "anyanwu", "udo")),
    ("Yoruba", ("adewale", "adebayo", "adeyemi", "ogunleye", "babatunde", "olawale", "afolabi",
                "oyelaran", "balogun", "adeniyi")),
)
# The language each people speaks lives with the naming cultures it belongs to, so a record that
# took its language from the ethnicity it had moves with the same table everywhere.


def coherent_ethnicity(name: str, ethnicity: str, religion: str) -> str:
    """The people a patient's own name and faith place them among, keeping the stored one when it fits.

    Args:
        name: The patient's full name.
        ethnicity: The stored ethnicity.
        religion: The stored religion.

    Returns:
        A coherent ethnicity.
    """
    if not _A_NORTHERN_NIGERIAN_PEOPLE.match(ethnicity.strip()):
        return ethnicity
    if not _A_SOUTHERN_NIGERIAN_CHURCH.search(religion):
        return ethnicity
    return _placed_by_surname(name) or ethnicity


def _placed_by_surname(name: str) -> Optional[str]:
    """The people a family name belongs to, or `None` where this list does not know it."""
    surname = name.strip().split()[-1].lower() if name.strip() else ""
    for people, names in _SURNAMES:
        if surname in names:
            return people
    return None


def coherent_language(language: str, was: str, now: str) -> str:
    """The language a patient speaks once their ethnicity has been corrected.

    A record whose language was taken from the ethnicity it had carries that language still, so it
    moves with the ethnicity; a language chosen independently of it, like English or Pidgin, stays.

    Args:
        language: The stored language.
        was: The ethnicity before correction.
        now: The ethnicity after correction.

    Returns:
        A coherent language.
    """
    if now == was or language.strip().lower() != was.strip().lower():
        return language
    spoken = THE_TONGUE_OF.get(now)
    return spoken[0] if spoken else language


def coherent_sociocultural(patient: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of a patient with occupation, marital status, household, decision maker, education, and proxy text made coherent.

    Args:
        patient: One patient record.

    Returns:
        The corrected copy.
    """
    corrected = dict(patient, sociocultural=dict(patient["sociocultural"]))
    age, sex = float(patient["age"]), patient["sex"]
    corrected["occupation"] = coherent_occupation(age, sex, patient["occupation"])
    corrected["marital_status"] = coherent_marital_status(age, sex, patient["marital_status"], patient.get("pregnancy_status"))
    sociocultural = corrected["sociocultural"]
    sociocultural["household_structure"] = coherent_household(age, sex, corrected["marital_status"], sociocultural["household_structure"])
    sociocultural["health_decision_maker"] = coherent_decision_maker(age, corrected["marital_status"], sociocultural["health_decision_maker"])
    sociocultural["education_level"] = coherent_education(age, corrected["occupation"], sociocultural["education_level"])
    was = str(sociocultural.get("ethnicity") or "")
    sociocultural["ethnicity"] = coherent_ethnicity(str(patient.get("name") or ""), was,
                                                    str(sociocultural.get("religion") or ""))
    corrected["language"] = coherent_language(str(patient.get("language") or ""), was,
                                              sociocultural["ethnicity"])
    corrected["proxy_details"] = proxy_description(corrected)
    return corrected


SELF_CONSULTATION_MIN_AGE = 13


def with_parent_proxy_for_young_child(patient: Dict[str, Any]) -> Dict[str, Any]:
    """A child too young to chat alone is represented by a parent.

    Args:
        patient: One patient record.

    Returns:
        A copy with a parent proxy when the patient is under the self-consultation age, else the record unchanged.
    """
    if patient["consultation_type"] != "Patient querying for self" or float(patient["age"]) >= SELF_CONSULTATION_MIN_AGE:
        return patient
    corrected = dict(patient, consultation_type="Mother / Father querying for her child")
    corrected["proxy_details"] = proxy_description(corrected)
    return corrected


# Individually reviewed background diagnoses that cannot apply at the patient's age. Each
# replacement keeps the documented clinical story (e.g. recurrent vomiting with poor weight
# gain in a toddler is paediatric reflux disease, not a chronic peptic ulcer).
BACKGROUND_CONDITION_REPLACEMENTS: Dict[Tuple[str, str], Tuple[str, Optional[str]]] = {
    ("PT000021", "Chronic Peptic Ulcer Disease"): (
        "Gastroesophageal reflux disease (GERD)",
        "Mother presenting ongoing concerns for her 2-year-old daughter, previously diagnosed with gastroesophageal reflux disease after recurrent vomiting episodes",
    ),
    ("PT000100", "Chronic Peptic Ulcer Disease"): (
        "Gastroesophageal reflux disease (GERD)",
        "Mother presenting ongoing concerns for her 16-month-old son, previously diagnosed with gastroesophageal reflux disease after recurrent vomiting and poor weight gain",
    ),
    ("PT000421", "Parkinson's Disease"): ("Epilepsy", None),
    ("PT000499", "Chronic Venous Insufficiency"): ("Congenital venous malformation (leg)", None),
    ("EV000221", "Vitiligo"): ("Eczema / Atopic Dermatitis", None),
}


def replaced_background_conditions(patient: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    """Apply the reviewed background-diagnosis replacements for one patient.

    Args:
        patient: One patient record.

    Returns:
        The corrected copy and the (old, new) condition-name pairs that changed.
    """
    renames = []
    corrected = dict(patient, medical_conditions=list(patient["medical_conditions"]))
    for position, condition in enumerate(patient["medical_conditions"]):
        replacement = BACKGROUND_CONDITION_REPLACEMENTS.get((patient["mrn_no"], condition))
        if replacement is None:
            continue
        new_condition, proxy_details = replacement
        corrected["medical_conditions"][position] = new_condition
        if proxy_details:
            corrected["proxy_details"] = proxy_details
        renames.append((condition, new_condition))
    return corrected, renames
