"""The disability flag follows the body the record describes."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_disability_flag_follow_the_body import (
    is_disabling,
    settled,
    the_sight_is_affected,
)

AN_EYE_EXAMINATION = [{"note": {"objective": "Horizontal nystagmus, marked photophobia."}}]


@pytest.mark.parametrize("condition", [
    "Below-knee amputation after a landmine blast",
    "Transtibial amputation, left",
    "Cerebral Palsy",
    "Spinal cord injury management",
    "Down syndrome, adult health review",
])
def test_a_condition_that_disables_by_itself_is_read_as_one(condition):
    assert is_disabling([condition])


@pytest.mark.parametrize("condition", ["Hypertension", "Albinism", "Type 2 Diabetes Mellitus"])
def test_a_condition_that_does_not_disable_by_itself_is_not(condition):
    assert not is_disabling([condition])


def test_an_empty_problem_list_disables_nobody():
    assert not is_disabling([])
    assert not is_disabling(None)


def test_a_disabling_condition_sets_the_flag():
    patient = {"medical_conditions": ["Cerebral Palsy"], "has_disability": False}
    assert settled(patient, [])
    assert patient["has_disability"] is True


def test_a_flag_already_set_is_left_alone():
    assert settled({"medical_conditions": ["Cerebral Palsy"], "has_disability": True}, []) == {}


def test_albinism_with_an_eye_finding_sets_the_flag():
    patient = {"medical_conditions": ["Albinism"], "has_disability": False}
    correction = settled(patient, AN_EYE_EXAMINATION)
    assert "eye examination" in "".join(correction)
    assert patient["has_disability"] is True


def test_albinism_with_no_eye_finding_is_left_as_the_cohort_has_it():
    patient = {"medical_conditions": ["Albinism"], "has_disability": False}
    assert settled(patient, [{"note": {"objective": "Chest clear."}}]) == {}
    assert patient["has_disability"] is False


def test_an_eye_examination_is_read_from_the_notes():
    assert the_sight_is_affected(AN_EYE_EXAMINATION)
    assert not the_sight_is_affected([])


def test_settling_a_patient_twice_changes_nothing_the_second_time():
    patient = {"medical_conditions": ["Albinism"], "has_disability": False}
    assert settled(patient, AN_EYE_EXAMINATION)
    assert settled(patient, AN_EYE_EXAMINATION) == {}
