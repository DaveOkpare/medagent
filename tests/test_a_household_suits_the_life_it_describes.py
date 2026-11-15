"""A household describes a life the record it sits in can hold.

Covers `let_a_household_suit_the_life_it_describes` and the half of `the_household_suits` that
never asked the question: a redraw refused a household that invented a marriage and allowed one
that made a seven-year-old the head of her house.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_household_suit_the_life_it_describes import (
    AS_THE_HOUSEHOLD_SHOULD_READ,
    A_GRADUATION_IS_RECENT_UNTIL,
    HOUSEHOLDS_NAMING_A_LIFE_THE_RECORD_DENIES,
    NOBODY_HEADS_A_HOUSEHOLD_UNDER,
    OF_THOSE_THE_MARRIAGE_PASS_ALSO_REACHES,
    the_household_names_a_life_the_record_denies,
    the_household_settled,
)
from sampling.let_no_two_records_be_one_person import the_household_suits

PATIENT_FILES = ("patients.json", "patient_eval.json")
A_ROW = pytest.mark.parametrize("row", AS_THE_HOUSEHOLD_SHOULD_READ,
                                ids=[row.mrn for row in AS_THE_HOUSEHOLD_SHOULD_READ])


def every_patient():
    """Every patient in both cohorts, keyed by record number."""
    return {str(patient.get("mrn_no")): patient
            for name in PATIENT_FILES
            for patient in read(ROOT / "src" / "data" / name)}


def a_patient(age, occupation, household):
    """A patient whose household may or may not describe the life their other fields give."""
    return {"age": age, "occupation": occupation,
            "sociocultural": {"household_structure": household}}


# ==========================================================================
# WHAT A HOUSEHOLD IS ALLOWED TO SAY
# ==========================================================================

def test_a_child_does_not_head_a_household():
    assert the_household_names_a_life_the_record_denies(
        a_patient(7, "Primary school pupil", "Head of household, several dependents"))


def test_the_youngest_the_corpus_lets_anybody_head_one_may_head_one():
    assert the_household_names_a_life_the_record_denies(
        a_patient(NOBODY_HEADS_A_HOUSEHOLD_UNDER, "Domestic worker",
                  "Head of household, several dependents")) is None


def test_a_year_younger_than_that_may_not():
    assert the_household_names_a_life_the_record_denies(
        a_patient(NOBODY_HEADS_A_HOUSEHOLD_UNDER - 1, "Domestic worker",
                  "Head of household, several dependents"))


def test_a_student_household_belongs_to_somebody_at_school():
    at_school = a_patient(21, "University student (studying law)",
                          "Shares a room in a hostel with two other students")
    assert the_household_names_a_life_the_record_denies(at_school) is None


def test_a_student_household_on_a_working_life_past_graduating_is_refused():
    assert the_household_names_a_life_the_record_denies(
        a_patient(43, "Import-export businessman", "Lives with roommates, recent graduate"))


def test_a_recent_graduate_the_corpus_writes_is_left_alone():
    """Five of the six records calling somebody a recent graduate run from 22 to 32."""
    for age in (22, 26, 31, 32, A_GRADUATION_IS_RECENT_UNTIL - 1):
        assert the_household_names_a_life_the_record_denies(
            a_patient(age, "Civil engineer", "Lives with roommates, recent graduate")) is None


def test_a_household_naming_nobody_in_particular_says_nothing_to_deny():
    assert the_household_names_a_life_the_record_denies(
        a_patient(7, "Primary school pupil", "Lives with parents and two siblings")) is None


# ==========================================================================
# THE THREE ROWS
# ==========================================================================

@A_ROW
def test_each_household_reads_as_the_row_settles_it(row):
    assert every_patient()[row.mrn]["sociocultural"]["household_structure"] == row.instead


@A_ROW
def test_no_row_leaves_a_household_its_own_record_still_denies(row):
    assert the_household_names_a_life_the_record_denies(every_patient()[row.mrn]) is None


@A_ROW
def test_each_household_is_one_the_corpus_already_writes_for_somebody(row):
    """Nothing here is a sentence written for the record; the pool is the corpus's own."""
    described = {str((patient.get("sociocultural") or {}).get("household_structure"))
                 for patient in every_patient().values()}
    assert row.instead in described


@A_ROW
def test_a_settled_household_is_not_written_twice(row):
    assert the_household_settled(every_patient()[row.mrn], row) is False


def test_a_record_holding_neither_household_is_refused(row=AS_THE_HOUSEHOLD_SHOULD_READ[0]):
    patient = {"sociocultural": {"household_structure": "Lives with an aunt"}}
    with pytest.raises(ValueError):
        the_household_settled(patient, row)


def test_the_roster_is_the_size_it_was_measured_as():
    assert len(AS_THE_HOUSEHOLD_SHOULD_READ) == HOUSEHOLDS_NAMING_A_LIFE_THE_RECORD_DENIES


def test_one_of_the_three_is_the_marriage_pass_reaching_the_same_record():
    from sampling.let_the_marriage_match_the_household import the_household_denies_the_partner

    also = [row.mrn for row in AS_THE_HOUSEHOLD_SHOULD_READ
            if the_household_denies_the_partner(
                {**every_patient()[row.mrn],
                 "sociocultural": {**(every_patient()[row.mrn].get("sociocultural") or {}),
                                   "household_structure": row.was}})]
    assert also == ["PT001484"]
    assert len(also) == OF_THOSE_THE_MARRIAGE_PASS_ALSO_REACHES


# ==========================================================================
# THE GUARD THAT LET THEM THROUGH
# ==========================================================================

def test_the_redraw_now_refuses_a_household_a_child_cannot_head():
    child = {"age": 7, "sex": "F", "marital_status": "Single",
             "occupation": "Primary school pupil", "sociocultural": {}}
    assert not the_household_suits(child, "Head of household, several dependents")
    assert the_household_suits(child, "Lives with parents and two siblings")


def test_the_redraw_now_refuses_a_household_that_takes_a_spouse_away():
    married = {"age": 43, "sex": "M", "marital_status": "Married",
               "occupation": "Import-export businessman", "sociocultural": {}}
    assert not the_household_suits(married, "Lives with roommates, recent graduate")
    assert not the_household_suits(married, "Lives alone")
    assert the_household_suits(married, "Lives with wife and two children")


def test_the_redraw_still_refuses_the_direction_it_always_did():
    single = {"age": 62, "sex": "M", "marital_status": "Single",
              "occupation": "Retired farmer", "sociocultural": {}}
    assert not the_household_suits(single, "Lives with wife and two children")
    assert the_household_suits(single, "Lives alone")


def test_no_record_in_either_cohort_holds_a_household_its_life_denies():
    adrift = sorted(mrn for mrn, patient in every_patient().items()
                    if the_household_names_a_life_the_record_denies(patient))
    assert adrift == []
