"""A brief calls its patient by the first name the header has, and by no other.

Covers `let_a_brief_call_its_patient_by_the_first_name_the_header_has`: no brief opens "The
patient", and none opens or speaks its persona sentence in the second half of the name.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_brief_call_its_patient_by_the_first_name_the_header_has import (
    COHORT_FILES, the_brief_naming_its_patient)

THE_CORPUS = {cohort: tuple(read(DATA_DIR / name) for name in files)
              for cohort, files in COHORT_FILES.items()}
AS_A_PATIENT_WHO_ASKS = {"name": "Achieng Adhiambo", "consultation_type": "Patient querying for self"}
AS_A_PATIENT_A_FRIEND_ASKS_FOR = {
    "name": "Amarachi Eze", "consultation_type": "Friend, colleague or neighbor acting as a proxy"}


def _segments(cohort):
    patients, seeds = THE_CORPUS[cohort]
    for patient in patients:
        for session in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                yield patient, segment


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_every_brief_opens_with_the_first_name_of_its_patient(cohort):
    wrong = [(patient["mrn_no"], segment["segment_id"]) for patient, segment in _segments(cohort)
             if not segment["details"].startswith(str(patient["name"]).split()[0])]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_no_persona_sentence_speaks_in_another_half_of_the_name(cohort):
    wrong = []
    for patient, segment in _segments(cohort):
        first, *others = str(patient["name"]).split()
        for other in (name for name in others if name != first and len(name) > 2):
            if re.search(rf"Persona guardrails for this segment: {re.escape(other)} is ",
                         segment["details"]):
                wrong.append((patient["mrn_no"], segment["segment_id"]))
    assert wrong == []


def test_the_second_half_of_a_name_is_made_the_first():
    brief = "Adhiambo opens this segment. Persona guardrails for this segment: Adhiambo is Calm."
    assert the_brief_naming_its_patient(brief, AS_A_PATIENT_WHO_ASKS) == (
        "Achieng opens this segment. Persona guardrails for this segment: Achieng is Calm.")


def test_the_patient_gives_way_to_a_name():
    assert the_brief_naming_its_patient(
        "The patient brings up Typhoid fever.", AS_A_PATIENT_WHO_ASKS
    ) == "Achieng brings up Typhoid fever."


def test_the_patient_gives_way_to_the_proxy_a_record_names():
    assert the_brief_naming_its_patient(
        "The patient brings up Typhoid fever.", AS_A_PATIENT_A_FRIEND_ASKS_FOR
    ).startswith("Amarachi's friend/neighbor (acting as proxy), speaking on Amarachi's behalf")


def test_a_brief_already_calling_its_patient_by_name_is_left_alone():
    brief = "Achieng brings up Typhoid fever. Adhiambo in a quoted note stays."
    assert the_brief_naming_its_patient(brief, AS_A_PATIENT_WHO_ASKS) == brief
