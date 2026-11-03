"""An occupation answers to the schooling the record gives beside it.

Covers `let_an_occupation_answer_to_the_schooling_it_needs` and the occupation-vs-education check
it leaves behind in `audit_persona_realism`. Each roster row is read back out of the record, and
the class is then measured over both cohorts, which the audit itself does not reach.
"""

import functools
import json
import pathlib

import pytest

from sampling.audit_persona_realism import (
    check_age_occupation,
    check_occupation_education,
    how_much_schooling,
)
from sampling.let_an_occupation_answer_to_the_schooling_it_needs import (
    A_CHILD_AT_PRIMARY_SCHOOL,
    A_DEGREE,
    A_LITERACY_NO_DEGREE_SITS_BESIDE,
    A_SCHOOL_CERTIFICATE,
    COHORT_PATIENTS,
    THE_SCHOOLING_A_CHILD_IS_ALREADY_IN,
    THE_SCHOOLING_A_POST_REQUIRES,
    a_literacy_the_level_allows,
    the_occupation_caught_up,
    the_occupations_a_schooling_cannot_reach,
    the_schooling_of,
    the_schooling_raised,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"

A_POST = pytest.mark.parametrize("row", THE_SCHOOLING_A_POST_REQUIRES,
                                 ids=[row.mrn for row in THE_SCHOOLING_A_POST_REQUIRES])
A_CHILD = pytest.mark.parametrize("row", THE_SCHOOLING_A_CHILD_IS_ALREADY_IN,
                                  ids=[row.mrn for row in THE_SCHOOLING_A_CHILD_IS_ALREADY_IN])


@functools.lru_cache(maxsize=1)
def every_persona():
    """Every persona in both cohorts, keyed by MRN."""
    personas = {}
    for named in COHORT_PATIENTS.values():
        for patient in json.loads((DATA_DIR / named).read_text(encoding="utf-8")):
            personas[patient["mrn_no"]] = patient
    return personas


@A_POST
def test_the_post_now_states_the_schooling_it_needs(row):
    assert the_schooling_of(every_persona()[row.mrn]) == row.instead


@A_POST
def test_the_post_the_roster_was_written_against_is_the_one_the_record_holds(row):
    assert every_persona()[row.mrn]["occupation"] == row.occupation


@A_POST
def test_the_raised_schooling_reaches_the_post(row):
    persona = every_persona()[row.mrn]
    assert check_occupation_education(persona["occupation"], the_schooling_of(persona)) is None


@A_POST
def test_the_raised_schooling_leaves_the_literacy_legal(row):
    assert a_literacy_the_level_allows(every_persona()[row.mrn], row.instead)


@A_POST
def test_the_post_is_not_raised_twice(row):
    assert the_schooling_raised(every_persona()[row.mrn], row) is None


@A_CHILD
def test_the_child_is_now_the_pupil_their_schooling_says_they_are(row):
    assert every_persona()[row.mrn]["occupation"] == A_CHILD_AT_PRIMARY_SCHOOL


@A_CHILD
def test_the_childs_schooling_is_the_one_the_roster_was_written_against(row):
    assert the_schooling_of(every_persona()[row.mrn]) == row.education


@A_CHILD
def test_the_childs_age_is_one_a_primary_pupil_belongs_to(row):
    persona = every_persona()[row.mrn]
    assert persona["age"] == row.age
    assert check_age_occupation(persona["age"], persona["occupation"]) is None


@A_CHILD
def test_the_child_is_not_caught_up_twice(row):
    assert the_occupation_caught_up(every_persona()[row.mrn], row) is None


def test_no_occupation_in_either_cohort_is_held_below_the_schooling_it_needs():
    short = [f"{mrn}: {persona['occupation']} / {the_schooling_of(persona)}"
             for mrn, persona in every_persona().items()
             if check_occupation_education(persona["occupation"], the_schooling_of(persona))]
    assert short == []


def test_no_persona_in_either_cohort_holds_a_degree_beside_a_low_literacy():
    both = [mrn for mrn, persona in every_persona().items()
            if the_schooling_of(persona) == A_DEGREE
            and persona.get("health_literacy") == A_LITERACY_NO_DEGREE_SITS_BESIDE]
    assert both == []


def test_no_occupation_in_either_cohort_belongs_to_another_age():
    wrong = [f"{mrn}: {persona['occupation']} at {persona['age']}"
             for mrn, persona in every_persona().items()
             if check_age_occupation(persona["age"], persona["occupation"])]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(COHORT_PATIENTS))
def test_the_pass_settles(cohort):
    patients = json.loads((DATA_DIR / COHORT_PATIENTS[cohort]).read_text(encoding="utf-8"))
    assert the_occupations_a_schooling_cannot_reach(patients) == []


def test_a_degree_is_refused_beside_a_low_literacy():
    persona = {"health_literacy": A_LITERACY_NO_DEGREE_SITS_BESIDE}
    assert not a_literacy_the_level_allows(persona, A_DEGREE)
    assert a_literacy_the_level_allows(persona, A_SCHOOL_CERTIFICATE)


def test_a_secondary_certificate_and_a_technical_diploma_attest_the_same_schooling():
    assert how_much_schooling("Secondary Education") == how_much_schooling(
        "Vocational / Technical Training")


def test_a_level_the_table_does_not_rank_reaches_no_verdict():
    assert how_much_schooling("Madrasa") is None
    assert check_occupation_education("Pharmacist", "Madrasa") is None


@pytest.mark.parametrize("occupation, schooling", [
    ("Hairdresser", "No Formal Education"),
    ("Retired pastoralist", "Primary Education"),
    ("Subsistence farmer (semi-retired)", "Primary Education"),
    ("Apprentice tailor", "No Formal Education"),
    ("Bricklayer / construction worker", "No Formal Education"),
    ("Security guard", "Primary Education"),
    ("Retired transport company manager", "No Formal Education"),
    ("Retired mine supervisor", "No Formal Education"),
    ("Secondary school student", "Primary Education"),
])
def test_an_occupation_a_primary_schooling_reaches_is_left_alone(occupation, schooling):
    assert check_occupation_education(occupation, schooling) is None


@pytest.mark.parametrize("occupation, schooling", [
    ("Government ministry official", "Primary Education"),
    ("Graphic designer, freelance", "No Formal Education"),
    ("Pharmacist", "Secondary Education"),
    ("Primary school teacher", "No Formal Education"),
])
def test_an_occupation_beyond_its_schooling_is_reported(occupation, schooling):
    assert check_occupation_education(occupation, schooling)


@pytest.mark.parametrize("age", [10, 11])
def test_a_pre_school_occupation_past_every_pre_school_age_is_reported(age):
    assert check_age_occupation(age, "None (pre-school age)")
