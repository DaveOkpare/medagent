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

from data.corpus_files import write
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
}

# What a session brief tells a persona about the way they talk. A medium-literacy brief says
# nothing about literacy, so only a low one contradicts a patient who turns out to be fluent.
A_LOW_LITERACY_BRIEF = (
    "their health literacy is low, so they'll reach for descriptive/colloquial terms, not clinical "
    "vocabulary, and may misuse a medical term if they attempt one")
A_HIGH_LITERACY_BRIEF = (
    "their health literacy is high, so some correct clinical terminology from them is plausible, "
    "not a red flag on its own")


def the_bracket_their_record_describes(patient: Dict[str, Any]) -> Optional[str]:
    """The income bracket a patient's own record puts them in, where the label understates it.

    Args:
        patient: The patient.

    Returns:
        The bracket to write, or `None` to keep the one they have.
    """
    if str(patient.get("mrn_no")) not in THE_UPPER_BRACKET:
        return None
    return SocioeconomicStatus.UPPER_INCOME.value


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
        sociocultural["socioeconomic_status"] = bracket
        changed["a senior post read as the top income bracket"] += 1
    education = the_education_their_trade_implies(patient)
    if education:
        sociocultural["education_level"] = education
        changed["a trade read as the training it takes"] += 1
    literacy = the_literacy_their_work_implies(patient)
    if literacy:
        patient["health_literacy"] = literacy
        changed["clinical work read as clinical fluency"] += 1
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
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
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
