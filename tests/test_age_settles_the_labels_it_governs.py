"""The labels a patient's age governs follow the age, and chronic lists hold chronic conditions."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_age_settle_the_labels_it_governs import (
    AN_EPISODE_NOT_A_BACKGROUND,
    AT_SCHOOL_STILL,
    NOT_A_CHILD_ANY_MORE,
    names_another_age,
    settled,
    the_age_in_words,
)
from sampling.patient_biodata_coherence import coherent_occupation


def a_patient(**fields):
    """A patient with the fields the age governs."""
    return {"mrn_no": "PT000001", "age": 30, "sex": "M", "occupation": "Market trader",
            "marital_status": "Single", "sociocultural": {"education_level": "Secondary Education"},
            "medical_conditions": [], **fields}


def test_a_child_cannot_be_a_university_student():
    patient = a_patient(age=13, occupation="University student")
    assert settled(patient)
    assert patient["occupation"] == AT_SCHOOL_STILL


def test_an_apprentice_is_left_at_their_apprenticeship():
    patient = a_patient(age=15, occupation="Apprentice tailor")
    assert "work the age can hold" not in settled(patient)
    assert patient["occupation"] == "Apprentice tailor"
    assert coherent_occupation(15.0, "F", "Apprentice tailor") == "Apprentice tailor"


def test_an_adult_is_not_filed_as_a_child():
    patient = a_patient(age=20, sex="F", marital_status="Not applicable (child)")
    assert settled(patient)
    assert patient["marital_status"] == NOT_A_CHILD_ANY_MORE


def test_a_child_is_still_filed_as_one():
    patient = a_patient(age=4, marital_status="Not applicable (child)", occupation="Not yet in school")
    assert "a marital status the age can hold" not in settled(patient)


def test_schooling_cannot_outrun_the_age():
    patient = a_patient(age=10, occupation="Primary school pupil",
                        sociocultural={"education_level": "Secondary Education"})
    assert settled(patient)
    assert patient["sociocultural"]["education_level"] == "Primary Education"


@pytest.mark.parametrize("said, age, expected", [
    ("their 81-year-old sibling", 75, "their 75-year-old sibling"),
    ("her 2‑year‑old daughter", 2, "her 2‑year‑old daughter"),
])
def test_the_age_in_the_proxy_text_is_the_patient_s(said, age, expected):
    assert the_age_in_words(said, age) == expected


def test_a_rounding_of_a_year_is_not_another_age():
    assert not names_another_age("their 75-year-old sibling", 74.6)
    assert names_another_age("their 81-year-old sibling", 75)


def test_the_proxy_keeps_its_own_words():
    patient = a_patient(age=75, proxy_details="Younger sibling presenting history for their "
                                              "81-year-old sibling")
    assert settled(patient)
    assert patient["proxy_details"].startswith("Younger sibling presenting history for their 75")


def test_an_episode_leaves_the_chronic_list_and_nothing_else_does():
    patient = a_patient(mrn_no="PT000549", age=45,
                        medical_conditions=["Hypertensive urgency", "Hypertension"])
    assert settled(patient)["an episode taken off the chronic list"] == 1
    assert patient["medical_conditions"] == ["Hypertension"]


def test_every_episode_read_by_hand_is_an_episode_and_not_a_condition():
    """A permanent consequence of an acute event is not an episode: an amputation stays."""
    assert not any("amputat" in named.lower() for named in AN_EPISODE_NOT_A_BACKGROUND.values())


def test_settling_a_patient_twice_changes_nothing_the_second_time():
    patient = a_patient(age=13, occupation="University student",
                        sociocultural={"education_level": "Secondary Education"})
    assert settled(patient)
    assert settled(patient) == {}
