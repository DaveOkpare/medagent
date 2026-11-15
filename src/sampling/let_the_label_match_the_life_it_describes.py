"""
Gives the training cohort the three social categories it never contained, by reading its own records.

A review called the cohorts' social distributions skewed and pointed at the evaluation set. It has
the direction backwards. The evaluation set is spread across every category the schema offers:
four income bands, five kinds of residence, six levels of education. The training set is the narrow
one, and three whole categories never occur in it at all -- no patient is Upper Income, none has
vocational or technical training, none lives in a camp -- while the benchmark scores a hundred and
forty-seven patients on exactly those three. A model trained on this corpus has never seen an
upper-income patient or a tradesperson, and is then tested on them. That is not a skewed
benchmark; it is a training set with holes the benchmark falls into.

Two of the three holes close out of the records themselves, because the labels contradict the lives
beside them.

Twelve patients are labelled Middle Income while their own records describe the top bracket: a
senior accountant, three bank managers, three architects, three civil engineers, a lawyer and a
business consultant, every one of them insured, urban, university-educated, on a smartphone and
recorded as not sensitive to the cost of data. A thirteenth, a textile businessman, looked the same
from the outside and is left alone, because his own notes say he misses insulin doses on cost and is
anxious about affording his treatment -- which is a life, not a bracket.

Twenty-one are labelled at the bottom of the four bands while holding a post that is paid a salary.
The band is called "Low Income / Subsistence", and subsistence is not what a lawyer, three
accountants, three civil engineers, two data analysts or a regional sales manager live at. Two of
them are the human-resources officers at a mining company that a review has now named in two
successive rounds, which is a fair reading of the pair and an incomplete one of the class.

Three ways the bottom band is right beside such a post, and each is a life rather than a label, so
each is left alone: thirteen posts nobody is paid for any more -- a retired bank manager, four
retired transport-company managers, three retired accountants -- and two whose house went, one to
the floods and a resettlement camp, one to a camp settlement. A pension that stopped and a
compound that was lost are both reasons to be living at subsistence with a professional title.

Six are their household's head and have somebody else deciding their care: "Head of household,
several dependents" beside "Head of Household (not the patient)", which cannot both describe one
person. Whether anybody actually speaks for them settles it. Five have nobody -- no companion, no
relative relaying a history, no brief in which anyone but the patient talks -- so the head of that
household is the patient and the patient decides. The sixth is eighty and widowed, and an adult
child attends, relays the history, is named the accompanying informant, is drawn into supervising
the pill-box, and opens a brief "speaking on Yaw's behalf rather than Yaw directly", twenty times
over in the chart and twenty in the sessions. For him the decision maker is right and the household
is the label that moves.

Fifty-three are labelled with secondary schooling while their occupation is a trade learned by
apprenticeship or at a technical college: tailors and seamstresses, hairdressers, mechanics,
electricians, carpenters, bricklayers. In these countries that training is what the schema calls
vocational, and secondary schooling understates it. The drivers stay where they are, because a
licence is not an education.

Seventeen are labelled with medium or low health literacy while working, or having worked, in
clinical care: nurses, pharmacists, physiotherapists, a nurse aide, two pharmacy students. Being
familiar with clinical concepts is their job. Two of the seventeen were recorded as having low
literacy, and their session briefs accordingly instruct the persona to reach for colloquial terms
and misuse clinical ones, so those briefs are rewritten to match; the other fifteen were medium,
and a medium brief says nothing about literacy at all, so nothing there contradicts the change.

The third hole does not close this way, and this pass does not pretend to close it. Nobody in the
training cohort lives in a camp, and no record implies that anybody does: the residence labels are
coherent with the distances beside them, urban patients averaging four kilometres from a facility
and rural ones sixteen. The same is true of the urban share. Those are choices made when the
skeletons were sampled, not contradictions sitting in the data, and the honest way to change them
is to build people who belong in those categories rather than to relabel people who do not.

Usage:
    python src/sampling/let_the_label_match_the_life_it_describes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.patient_biodata_coherence import VOCATIONAL_MIN_AGE, coherent_education
from schema.patients import EducationLevel, HealthLiteracy, SocioeconomicStatus

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# Labelled Middle Income while the record beside the label describes the top bracket: each of these
# is insured, urban, university-educated, on a smartphone and not sensitive to the cost of data, and
# each holds a senior or proprietorial post. PT000269 meets every one of those tests and is
# deliberately absent, because his notes record missed insulin doses on cost.
THE_UPPER_BRACKET = frozenset({
    "PT000069",  # Senior accountant
    "PT000115",  # Architect
    "PT000154",  # Civil engineer
    "PT000193",  # Business consultant
    "PT000265",  # Civil engineer
    "PT000389",  # Bank manager
    "PT000394",  # Civil engineer
    "PT000437",  # Retired bank manager
    "PT000448",  # Architect
    "PT000470",  # Bank manager
    "PT000495",  # Lawyer
    "PT000568",  # Architect
    # Two more arrived with `let_a_serial_catastrophe_go_to_its_own_patient`, minted beside
    # PT000069 and PT000389 and carrying their lives: each is insured, urban, university-educated,
    # on reliable data they are not sensitive to the cost of, and in the same senior post.
    "PT001465",  # Senior accountant
    "PT001518",  # Bank manager
})
# A trade learned by apprenticeship or at a technical college. Driving is excluded: a licence is
# not an education, and the corpus's drivers keep the secondary schooling they are recorded with.
A_TRAINED_TRADE = re.compile(
    r"tailor|seamstress|hairdress|barber|mechanic|electrician|carpenter|plumber|bricklay|mason|"
    r"welder|fitter|panel\s*beat|vulcanis|vulcaniz|upholster|cobbler|baker|technician", re.I)
# Work that consists of clinical concepts. "Medical leave" is not clinical work, and a community
# health volunteer is trained to carry messages rather than to read a chart, so neither matches.
CLINICAL_WORK = re.compile(
    r"\bnurse\b|\bnurse aide\b|midwife|pharmacist|\bpharmacy\b|physiotherapist|clinical officer|"
    r"laboratory scientist|laboratory technologist", re.I)

# Six patients carry a note about concealing an illness they do not have: a woman guarded about
# an HIV status nowhere in her record, a man whose community reads seizures he has never had, two
# women minimising a tramadol dependence nobody has recorded. Each note is real about somebody,
# and was drawn apart from the record it landed beside.
#
# What replaces it is read off that record, because what a person hides is particular to what they
# have. Three had no stigmatised condition at all, and theirs are written from the illness their
# own notes do record; three had something the note could have been about all along.
WHAT_THEY_ACTUALLY_CONCEAL = {
    # Extrapulmonary TB, diagnosed in the emergency department. In Nigerian cities a tuberculosis
    # diagnosis is widely assumed to mean HIV, which is the stigma she would actually carry.
    "PT000606": "Has told nobody outside the household about the tuberculosis, because in her "
                "neighbourhood a TB diagnosis is taken to mean HIV",
    # Vitamin B12 deficiency anaemia carries no stigma, and nothing in her record carries any.
    "PT000651": None,
    # Non-diabetic peripheral neuropathy. In Sierra Leone numb feet and the skin changes that come
    # with them are read by neighbours as leprosy, which is what he would be hiding.
    "PT000655": "Keeps the numbness and the changes in his feet from anyone outside the family, "
                "because neighbours have taken them for leprosy",
    # Epistaxis carries no stigma. Childlessness at forty-four, in the household her own record
    # describes as "no children yet", carries a great deal of it.
    "PT000660": "Turns aside questions about having no children after years of marriage, which "
                "draws steady comment from her husband's family",
    # Epilepsy and Parkinson's disease. The note's shape was right and its illness was wrong: a
    # community reading a condition as spiritual affliction is exactly epilepsy in rural Rwanda.
    "PT000724": "Will not let anyone outside the household see a seizure, because neighbours read "
                "them as spiritual affliction rather than illness",
    # Benign prostatic hyperplasia. Men delay presenting with it for years, and what is concealed
    # is the nocturia and what it has cost them as a husband.
    "PT000735": "Raises the night-time urinating with a clinician and with nobody else, and avoids "
                "the question of what it has cost him as a husband",
    # The other way about: a record documenting stigma beside an empty field. Epilepsy and
    # albinism, aged twelve. Her epilepsy visit records that she "feels embarrassed and has been
    # excluded from school activities because of her epilepsy" and assesses the presentation as
    # "driven largely by stigma and discrimination related to her condition"; her skin visit
    # records her mother's concern about "the cosmetic impact and potential stigma at school"; and
    # a whole session segment is titled "Epilepsy-related stigma and mental health comorbidity".
    # School is where both of her conditions are stigmatised, so that is what the field says.
    "PT000308": "Has been left out of school activities because of her seizures, and her mother "
                "worries that her skin draws comment there too",
}

# What a session brief tells a persona about the way they talk. A medium-literacy brief says
# nothing about literacy, so only a low one contradicts a patient who turns out to be fluent.
A_LOW_LITERACY_BRIEF = (
    "their health literacy is low, so they'll reach for descriptive/colloquial terms, not clinical "
    "vocabulary, and may misuse a medical term if they attempt one")
A_HIGH_LITERACY_BRIEF = (
    "their health literacy is high, so some correct clinical terminology from them is plausible, "
    "not a red flag on its own")


# A post that is held for a salary rather than worked for a living: the bottom bracket is named
# "Low Income / Subsistence", and subsistence is what a lawyer, an accountant or a civil engineer
# is not living at. Twenty-one patients hold one of these and carry that bracket, among them two a
# reviewer has now named twice.
A_SALARIED_POST = re.compile(
    r"\b(officer|manager|accountant|engineer|lawyer|architect|executive|administrator|banker|"
    r"auditor|consultant|analyst|pharmacist|lecturer|surveyor)\b", re.I)
# Three ways the bracket can be right beside such a post, and each is a life rather than a label:
# a pension that stopped at a post nobody is paid for any more, and a flood or a conflict that
# took the house the salary paid for.
A_POST_NOBODY_IS_PAID_FOR = re.compile(r"\bretired\b|\bformer(?:ly)?\b|unemployed", re.I)
NOT_DISPLACED = "Not displaced"
A_CAMP = "Camp"
THE_BRACKET_ABOVE_SUBSISTENCE = SocioeconomicStatus.LOWER_MIDDLE_INCOME.value


# Six patients are their household's head and have somebody else deciding their care: the
# household structure says "Head of household, several dependents" and the decision maker says
# "Head of Household (not the patient)", which cannot both be true of one person. Which label is
# wrong is settled by whether anybody actually speaks for them in the record.
#
# Five of the six have nobody: no companion, no relative relaying a history, no brief in which
# anyone but the patient talks. For them the head of the household is the patient, so the patient
# decides. ("Accompanied by" appears twice in the fisherman's chart and both are the ordinary
# clinical sense -- "fever accompanied by frontal headache" -- rather than a companion.)
WHO_ACTUALLY_DECIDES: Dict[str, str] = {
    "EV000039": "Self",   # civil servant, 57, eleven visits, nobody else in any of them
    "EV000076": "Self",   # security guard, 29
    "EV000110": "Self",   # fisherman, 29, twenty-one visits
    "EV000276": "Self",   # semi-retired subsistence farmer, 63
    "EV000319": "Self",   # domestic worker, 19
}
# The sixth has an adult child who attends, relays the history, is named the accompanying
# informant, is drawn into supervising the pill-box, and whose brief opens "Yaw's adult child,
# speaking on Yaw's behalf rather than Yaw directly" -- twenty mentions across the chart and twenty
# across the sessions. He is eighty and widowed, and the label that is wrong is the other one.
WHOSE_HOUSEHOLD_SOMEBODY_ELSE_HEADS: Dict[str, str] = {
    "EV000164": "Lives with adult children who help provide care",
}


# Thirty evaluation patients carry the top income bracket and not one of them is a life it
# describes: an infant of four months, a three-year-old not yet in school, two primary school
# pupils, a secondary school student, three bricklayers, a boda-boda rider, a long-distance truck
# driver, three fish traders, a mechanic, a tailor, a seamstress, a nurse aide, and a semi-retired
# subsistence farmer with no formal education. The guard that holds the training cohort to twelve
# -- insured, urban, university-educated, in a senior post -- reads `patients.json` alone, so the
# evaluation side was never asked.
#
# Each takes the bracket this corpus itself gives that occupation: the commonest band among every
# other patient who does the same work, counted across both cohorts with the top bracket left
# out. Every one of the thirty has peers to read it from, so none of these is invented. The
# evaluation cohort keeps no upper-income patient, which is the owner's decision, taken because
# none of the thirty could support the label without rewriting the life underneath it.
WHOSE_BRACKET_THEIR_WORK_CANNOT_REACH: Dict[str, str] = {
    'EV000011': 'Low Income / Subsistence',  # subsistence farmer, semi-retired, no formal education
    'EV000021': 'Lower-Middle Income',  # out-of-school youth at the family stall, 13
    'EV000028': 'Low Income / Subsistence',  # civil servant in a local government office
    'EV000041': 'Middle Income',  # fish trader, 21
    'EV000051': 'Low Income / Subsistence',  # bricklayer
    'EV000073': 'Low Income / Subsistence',  # primary school pupil, 8
    'EV000077': 'Middle Income',  # boda-boda rider
    'EV000079': 'Low Income / Subsistence',  # bricklayer
    'EV000085': 'Low Income / Subsistence',  # tailor
    'EV000089': 'Low Income / Subsistence',  # long-distance truck driver
    'EV000096': 'Low Income / Subsistence',  # infant of four months
    'EV000118': 'Low Income / Subsistence',  # primary school pupil, 12
    'EV000122': 'Lower-Middle Income',  # primary school teacher
    'EV000137': 'Lower-Middle Income',  # primary school teacher
    'EV000140': 'Lower-Middle Income',  # primary school teacher
    'EV000148': 'Middle Income',  # fish trader
    'EV000208': 'Low Income / Subsistence',  # three years old, not yet in school
    'EV000215': 'Lower-Middle Income',  # retired teacher
    'EV000220': 'Lower-Middle Income',  # retired teacher
    'EV000234': 'Lower-Middle Income',  # retired teacher
    'EV000255': 'Lower-Middle Income',  # retired teacher
    'EV000302': 'Low Income / Subsistence',  # nurse aide
    'EV000303': 'Lower-Middle Income',  # retired teacher
    'EV000316': 'Lower-Middle Income',  # primary school teacher
    'EV000326': 'Middle Income',  # mechanic
    'EV000340': 'Low Income / Subsistence',  # bricklayer
    'EV000363': 'Low Income / Subsistence',  # secondary school student, 12
    'EV000364': 'Lower-Middle Income',  # bank officer
    'EV000376': 'Middle Income',  # fish trader
    'EV000384': 'Lower-Middle Income',  # seamstress
}


def the_bracket_their_work_cannot_reach(patient: Dict[str, Any]) -> Optional[str]:
    """The bracket a patient's work reaches, where the label sits above it.

    Args:
        patient: The patient.

    Returns:
        The bracket to write, or `None` to keep the one they have.
    """
    return WHOSE_BRACKET_THEIR_WORK_CANNOT_REACH.get(str(patient.get("mrn_no")))


def the_decision_maker_their_record_shows(patient: Dict[str, Any]) -> Optional[str]:
    """Who decides, where the label says somebody who is the patient.

    Args:
        patient: The patient.

    Returns:
        The decision maker to write, or `None` to keep the one they have.
    """
    return WHO_ACTUALLY_DECIDES.get(str(patient.get("mrn_no")))


def the_household_their_record_shows(patient: Dict[str, Any]) -> Optional[str]:
    """The household a patient's record describes, where the label makes them its head.

    Args:
        patient: The patient.

    Returns:
        The household structure to write, or `None` to keep the one they have.
    """
    return WHOSE_HOUSEHOLD_SOMEBODY_ELSE_HEADS.get(str(patient.get("mrn_no")))


def the_bracket_a_salaried_post_rules_out(patient: Dict[str, Any]) -> Optional[str]:
    """The bracket a patient's working life rules out, where the label sits below it.

    Args:
        patient: The patient.

    Returns:
        The bracket to write, or `None` to keep the one they have.
    """
    sociocultural = patient.get("sociocultural") or {}
    if sociocultural.get("socioeconomic_status") != SocioeconomicStatus.LOW_INCOME.value:
        return None
    occupation = str(patient.get("occupation") or "")
    if not A_SALARIED_POST.search(occupation) or A_POST_NOBODY_IS_PAID_FOR.search(occupation):
        return None
    if (sociocultural.get("displacement_status") != NOT_DISPLACED
            or A_CAMP in str(sociocultural.get("residence_type"))):
        return None
    return THE_BRACKET_ABOVE_SUBSISTENCE


def the_bracket_their_record_describes(patient: Dict[str, Any]) -> Optional[str]:
    """The income bracket a patient's own record puts them in, where the label understates it.

    Args:
        patient: The patient.

    Returns:
        The bracket to write, or `None` to keep the one they have.
    """
    if str(patient.get("mrn_no")) in THE_UPPER_BRACKET:
        return SocioeconomicStatus.UPPER_INCOME.value
    return the_bracket_a_salaried_post_rules_out(patient)


def the_education_their_trade_implies(patient: Dict[str, Any]) -> Optional[str]:
    """The level of education a patient's work implies, where the label understates it.

    A trade is learned by apprenticeship or at a technical college; a profession is not held at
    all without finishing a post-secondary qualification. `patient_biodata_coherence` owns the
    second reading, including which occupations are assistants to a profession rather than the
    profession, so it is asked rather than restated here.

    It is asked through `coherent_education`, which also holds the age gates, because a thirteen-
    year-old apprentice tailor has not finished a vocational qualification -- she is in the middle
    of one. Reading the occupation without the age promoted six of them and the age pass put them
    back, every run, for ever.

    Args:
        patient: The patient.

    Returns:
        The level to write, or `None` to keep the one they have.
    """
    sociocultural = patient.get("sociocultural") or {}
    standing = str(sociocultural.get("education_level") or "")
    occupation = str(patient.get("occupation") or "")
    age = float(patient.get("age") or 0)
    if (standing == EducationLevel.SECONDARY.value and age >= VOCATIONAL_MIN_AGE
            and A_TRAINED_TRADE.search(occupation)):
        return EducationLevel.VOCATIONAL.value
    qualified = coherent_education(age, occupation, standing)
    return qualified if qualified != standing else None


def the_literacy_their_work_implies(patient: Dict[str, Any]) -> Optional[str]:
    """The health literacy a patient's clinical work implies, where the label understates it.

    Args:
        patient: The patient.

    Returns:
        The literacy to write, or `None` to keep the one they have.
    """
    if not CLINICAL_WORK.search(str(patient.get("occupation") or "")):
        return None
    if patient.get("health_literacy") == HealthLiteracy.HIGH.value:
        return None
    return HealthLiteracy.HIGH.value


def relabelled(patient: Dict[str, Any]) -> Counter:
    """Writes each label the patient's own record contradicts.

    Args:
        patient: The patient, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    sociocultural = patient.get("sociocultural") or {}
    bracket = the_bracket_their_record_describes(patient)
    if bracket and sociocultural.get("socioeconomic_status") != bracket:
        told = ("a senior post read as the top income bracket"
                if bracket == SocioeconomicStatus.UPPER_INCOME.value
                else "a salaried post read out of the subsistence bracket")
        sociocultural["socioeconomic_status"] = bracket
        changed[told] += 1
    education = the_education_their_trade_implies(patient)
    if education:
        sociocultural["education_level"] = education
        changed["a trade read as the training it takes"] += 1
    literacy = the_literacy_their_work_implies(patient)
    if literacy:
        patient["health_literacy"] = literacy
        changed["clinical work read as clinical fluency"] += 1
    reached = the_bracket_their_work_cannot_reach(patient)
    if reached and sociocultural.get("socioeconomic_status") != reached:
        sociocultural["socioeconomic_status"] = reached
        changed["the top bracket read back to what the work reaches"] += 1
    decides = the_decision_maker_their_record_shows(patient)
    if decides and sociocultural.get("health_decision_maker") != decides:
        sociocultural["health_decision_maker"] = decides
        changed["the head of the household read as the patient who is it"] += 1
    household = the_household_their_record_shows(patient)
    if household and sociocultural.get("household_structure") != household:
        sociocultural["household_structure"] = household
        changed["a household read as the one whose head speaks for them"] += 1
    mrn = str(patient.get("mrn_no") or "")
    if mrn in WHAT_THEY_ACTUALLY_CONCEAL:
        conceals = WHAT_THEY_ACTUALLY_CONCEAL[mrn]
        if sociocultural.get("stigma_sensitivity") != conceals:
            sociocultural["stigma_sensitivity"] = conceals
            changed["a stigma read off the record it belongs to"] += 1
    return changed


def the_brief_that_matches(details: str) -> Tuple[str, bool]:
    """One session brief with its instruction about colloquial speech corrected.

    Args:
        details: The brief for one segment.

    Returns:
        The brief, and whether it changed.
    """
    if A_LOW_LITERACY_BRIEF not in details:
        return details, False
    return details.replace(A_LOW_LITERACY_BRIEF, A_HIGH_LITERACY_BRIEF), True


def the_briefs_that_match(seeds_for_patient: Dict[str, Any]) -> int:
    """Corrects every brief that tells a now-fluent persona to reach for colloquial terms.

    Args:
        seeds_for_patient: One patient's session seeds, changed in place.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for session in seeds_for_patient.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = segment.get("details")
            if not isinstance(details, str):
                continue
            corrected, moved = the_brief_that_matches(details)
            if moved:
                segment["details"] = corrected
                changed += 1
    return changed


def the_spread_of(patients: Any) -> Dict[str, Dict[str, int]]:
    """How many patients each social category holds.

    Args:
        patients: The cohort.

    Returns:
        A count by category, for each of the three fields this pass settles.
    """
    spread: Dict[str, Counter] = {"income": Counter(), "education": Counter(),
                                  "literacy": Counter()}
    for patient in patients:
        sociocultural = patient.get("sociocultural") or {}
        spread["income"][str(sociocultural.get("socioeconomic_status"))] += 1
        spread["education"][str(sociocultural.get("education_level"))] += 1
        spread["literacy"][str(patient.get("health_literacy")).split(" (")[0]] += 1
    return {field: dict(counted.most_common()) for field, counted in spread.items()}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Relabel one cohort's patients against the lives their records describe."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patient_file)
    seeds = read(DATA_DIR / seed_file)
    changed: Counter = Counter()
    before = the_spread_of(patients)
    for patient in patients:
        moved = relabelled(patient)
        changed.update(moved)
        if moved["clinical work read as clinical fluency"]:
            briefs = the_briefs_that_match(seeds.get(str(patient.get("mrn_no"))) or {})
            changed["a session brief stopped asking for colloquial speech"] += briefs
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        if changed["a session brief stopped asking for colloquial speech"]:
            write(DATA_DIR / seed_file, seeds)
    return {"changed": dict(changed), "before": before, "after": the_spread_of(patients)}


def main() -> None:
    """Let every social label match the life the record describes beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
