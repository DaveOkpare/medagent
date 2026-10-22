"""
Brings twenty biodata labels to what the life beside them affords.

Three pairs of fields contradict each other, each in the same direction: a label claiming more than
the rest of the record supports.

Twelve patients are recorded as upper income while living in an informal settlement or an urban
slum, and every one of their occupations says the same thing as the address -- an apprentice
tailor, a petty trader with a market stall, a subsistence farmer, a security guard, a domestic
worker, two schoolchildren. The residence is an address and the work is a job; the income band is
the only one of the three that is a judgement, so it takes the band below.

Eight adults have primary schooling and high health literacy, which the corpus defines as being
familiar with clinical concepts: a tailor, a fish trader, two retired farmers, a retired trader, a
cocoa farmer. Health literacy that high is learned somewhere, and nothing in these records says
where, so each takes the middle band -- which is still the commonest in the corpus and still lets
them follow an explanation.

Ten notes call a patient something their own age denies: an "older adult" at forty-seven and at
fifty-eight, an "adolescent male" at eighty-six, a "well-nourished teenage female" at eighty, a
"healthy adolescent" at sixty-six. Each is read by hand, because what replaces the word depends on
what the sentence is doing with it.

Left alone: a category called "Geriatric & Elderly Care", a diagnosis named "Pressure ulcers in a
bedridden elderly patient", an assistant whose focus area is adolescent health, and a note that
mentions the patient's own elderly parent or teenage son. None of those is a claim about this
patient's age.

Usage:
    python src/sampling/let_the_label_say_what_the_life_affords.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import build_segment_details
from sampling.patient_biodata_coherence import coherent_education

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The band a slum address and a market stall do not reach, and the one below it.
AN_UPPER_INCOME = "Upper Income"
THE_BAND_BELOW_IT = "Middle Income"
A_SETTLEMENT_WITHOUT_SERVICES = re.compile(r"Informal Settlement|Slum|Camp", re.IGNORECASE)

# Schooling that does not on its own account for knowing clinical concepts, the literacy that
# claims it, and the band the corpus uses for somebody who follows an explanation without the
# vocabulary.
LITTLE_SCHOOLING = re.compile(r"No Formal|Primary Education", re.IGNORECASE)
A_CLINICAL_VOCABULARY = "High Health Literacy (Familiar with clinical concepts)"
WHAT_AN_EXPLANATION_REACHES = "Medium Health Literacy"
# A child's health literacy is the caregiver's, so the question only arises for a grown patient.
IT_IS_THEIR_OWN_LITERACY_AT = 18.0

# The schooling a descriptive, colloquial vocabulary does not sit with, and the one it does. The
# correction runs this way round because health literacy is quoted in every segment brief the
# patient appears in, while their education level is not.
A_DEGREE = re.compile(r"Tertiary Education", re.IGNORECASE)
A_DESCRIPTIVE_VOCABULARY = "Low Health Literacy (Relies on descriptive/colloquial terms)"
THE_SCHOOLING_IT_SITS_WITH = "Secondary Education"

# A note calling a patient an age they are not, read by hand. The passage as it stands, and as the
# patient's own age has it.
AS_THE_AGE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000044": ((7, "assessment", "High nicotine dependence in an older adult motivated to quit",
                  "High nicotine dependence in a man of forty-seven motivated to quit"),),
    "PT000134": ((9, "assessment", "1. Suspected neglect of an older adult (moderate "
                  "presentation)", "1. Suspected neglect of a dependent adult (moderate "
                  "presentation)"),
                 (12, "assessment", "1. Suspected neglect of an older adult (ICD‑10 T74.0)",
                  "1. Suspected neglect of a dependent adult (ICD‑10 T74.0)")),
    "PT000169": ((11, "assessment", "moderate presentation in an older adult with background",
                  "moderate presentation in a man of fifty-nine with background"),
                 (23, "assessment", "Moderate urge urinary incontinence in an older adult with "
                  "LADA", "Moderate urge urinary incontinence in a man of fifty-nine with LADA")),
    "PT000272": ((11, "assessment", "Adolescent substance experimentation under peer influence",
                  "Substance experimentation under peer influence in a young adult"),),
    "PT001357": ((1, "assessment", "First unprovoked generalized seizure in an otherwise healthy "
                  "adolescent", "First unprovoked generalized seizure in an otherwise healthy man "
                  "of sixty-six"),),
    "PT001419": ((1, "objective", "Alert, oriented, well‑nourished teenage female",
                  "Alert, oriented, well‑nourished woman"),),
    "PT001420": ((1, "objective", "Alert, cooperative teenage female",
                  "Alert, cooperative woman"),),
    "EV000229": ((19, "assessment", "High falls risk in an older adult (Z91.8)",
                  "High falls risk in a woman of fifty-eight (Z91.8)"),),
    "EV000451": ((1, "objective", "Alert but somnolent adolescent male",
                  "Alert but somnolent elderly man"),),
}


def the_income_settled(patient: Dict[str, Any]) -> int:
    """Put one patient's income band where their address and their work put it, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the band changed, `0` otherwise.
    """
    culture = patient.get("sociocultural") or {}
    if str(culture.get("socioeconomic_status")) != AN_UPPER_INCOME:
        return 0
    if not A_SETTLEMENT_WITHOUT_SERVICES.search(str(culture.get("residence_type") or "")):
        return 0
    culture["socioeconomic_status"] = THE_BAND_BELOW_IT
    return 1


def the_literacy_settled(patient: Dict[str, Any]) -> int:
    """Put one adult's health literacy where their schooling reaches, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the band changed, `0` otherwise.
    """
    if float(patient.get("age") or 0) < IT_IS_THEIR_OWN_LITERACY_AT:
        return 0
    if str(patient.get("health_literacy")) != A_CLINICAL_VOCABULARY:
        return 0
    schooling = str((patient.get("sociocultural") or {}).get("education_level") or "")
    if not LITTLE_SCHOOLING.search(schooling):
        return 0
    patient["health_literacy"] = WHAT_AN_EXPLANATION_REACHES
    return 1


def the_schooling_settled(patient: Dict[str, Any]) -> int:
    """Put one adult's schooling where their own vocabulary puts it, in place.

    A trade that takes a degree keeps the degree, and `the_vocabulary_settled` moves the literacy
    instead. Schooling is the label that moves by default, because health literacy is quoted in
    every brief the patient appears in and their education level is not.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the level changed, `0` otherwise.
    """
    if not _a_degree_without_the_words(patient):
        return 0
    if the_trade_needs_the_degree(patient):
        return 0
    (patient.get("sociocultural") or {})["education_level"] = THE_SCHOOLING_IT_SITS_WITH
    return 1


def the_trade_needs_the_degree(patient: Dict[str, Any]) -> bool:
    """Whether the patient's own work would put the degree back if the schooling came down.

    The question is what the occupation requires, not what the stored level says, so it is asked of
    the level the correction would leave behind.

    Args:
        patient: The patient.

    Returns:
        `True` where the trade is not held without a post-secondary qualification.
    """
    return coherent_education(float(patient.get("age") or 0), str(patient.get("occupation") or ""),
                              THE_SCHOOLING_IT_SITS_WITH) != THE_SCHOOLING_IT_SITS_WITH


def _a_degree_without_the_words(patient: Dict[str, Any]) -> bool:
    """Whether a grown patient holds a degree and a vocabulary that does not reach a clinical term."""
    return (float(patient.get("age") or 0) >= IT_IS_THEIR_OWN_LITERACY_AT
            and str(patient.get("health_literacy")) == A_DESCRIPTIVE_VOCABULARY
            and bool(A_DEGREE.search(str((patient.get("sociocultural") or {})
                                         .get("education_level") or ""))))


def the_vocabulary_settled(patient: Dict[str, Any]) -> int:
    """Put one adult's health literacy where their own trade puts it, in place.

    An architect and a schoolteacher trained for years in the language their work is written in.
    Where the trade corroborates the degree, the label that cannot stand is the literacy.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the band changed, `0` otherwise.
    """
    if not _a_degree_without_the_words(patient):
        return 0
    if not the_trade_needs_the_degree(patient):
        return 0
    patient["health_literacy"] = WHAT_AN_EXPLANATION_REACHES
    return 1


def the_briefs_rebuilt(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Rebuild every brief of one patient's conversations, in place.

    A brief states what vocabulary the patient reaches for, so a corrected health literacy leaves
    every one of their briefs saying the opposite of their header.

    Args:
        patient: The patient, whose literacy the briefs quote.
        record: Their conversations, corrected in place.

    Returns:
        How many briefs changed.
    """
    timeline = {entry.get("event_index"): entry
                for entry in patient.get("expected_event_timeline") or ()}
    sessions = {str(one.get("session_id")): one for one in record.get("sessions") or ()}
    changed = 0
    for session in sessions.values():
        for segment in session.get("segments") or ():
            written = build_segment_details(segment, patient, session, timeline, sessions)
            if segment.get("details") != written:
                segment["details"] = written
                changed += 1
    return changed


def the_age_words_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Take an age out of one record's notes that the patient's own age denies, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for event, field, was, instead in AS_THE_AGE_READS.get(mrn) or ():
        for encounter in encounters:
            if encounter["metadata"]["event_index"] != event:
                continue
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if isinstance(written, str) and was in written:
                body[field] = written.replace(was, instead)
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's labels."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    income = sum(the_income_settled(patient) for patient in patients)
    literacy = sum(the_literacy_settled(patient) for patient in patients)
    schooling = sum(the_schooling_settled(patient) for patient in patients)
    reworded = [patient for patient in patients if the_vocabulary_settled(patient)]
    vocabulary = len(reworded)
    briefs = sum(the_briefs_rebuilt(patient, seeds.get(patient["mrn_no"]) or {})
                 for patient in reworded)
    words = sum(the_age_words_settled(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                for patient in patients)
    counted = {"an income band brought to the address and the work beside it": income,
               "a health literacy brought to the schooling behind it": literacy,
               "a schooling brought to the vocabulary the patient uses": schooling,
               "a health literacy brought to the trade that corroborates the degree": vocabulary,
               "an age taken out of a note the patient's own age denies": words,
               "a brief rebuilt for the literacy it quotes": briefs}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        if income or literacy or schooling or vocabulary:
            write(DATA_DIR / patients_file, patients)
        if words:
            write(DATA_DIR / emr_file, emr)
        if briefs:
            write(DATA_DIR / seeds_file, seeds)
    return counted


def main() -> None:
    """Let the label say what the life affords."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
