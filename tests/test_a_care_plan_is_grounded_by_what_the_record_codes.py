"""A care plan is grounded by the diagnoses its record codes, not only by the problem list.

Covers the grounding `audit_session_seeds_v2.check_care_plan_lock` reads: the visits' own coded
diagnoses, under the record's own name for the condition, the four end-of-life discussions that
assert no diagnosis at all, and the census of what the check is left reporting.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import semantic_checks as checks

from data.condition_profiles import ConditionKind, profile_for
from data.corpus_files import read
from sampling.audit_session_seeds_v2 import check_care_plan_lock, diagnoses_the_record_codes
from sampling.conversation import _CARE_PLAN_SITUATIONAL_EXEMPTIONS
from schema.conversations import DiscussionType

A_LOCKED_CATEGORY = "Mental, Behavioural & Substance Use Health"
A_DIAGNOSIS_A_PLAN_PRESUPPOSES = "Bipolar Disorder"

# What was measured. The check read the problem list alone and reported seventy-one; reading each
# visit's coded diagnoses, under the record's own name for the condition, answers forty-four of
# them, and the four end-of-life discussions answer another twelve.
FLAGS_BEFORE_THE_RECORD_WAS_READ = 71
FLAGS_THE_CODED_DIAGNOSES_ANSWER = 44
FLAGS_THE_END_OF_LIFE_DISCUSSIONS_ANSWER = 12
CARE_PLAN_LOCKS_LEFT = 15
THE_END_OF_LIFE_DISCUSSIONS = ("Advance care planning discussion",
                              "Do-not-resuscitate (DNR) discussion support",
                              "Hospice / home-based terminal care guidance",
                              "Bereavement support for family")


def a_care_plan(condition: str) -> dict:
    """A care-plan segment for a condition, in a category the lock covers."""
    return {"discussion_type": DiscussionType.CARE_PLAN_DEVELOPMENT.value,
            "specific_condition_name": condition,
            "category": A_LOCKED_CATEGORY,
            "segment_id": "SEG-01"}


def a_patient(*conditions: str) -> SimpleNamespace:
    """A stand-in for the one field the lock reads off a patient."""
    return SimpleNamespace(medical_conditions=list(conditions))


# ==========================================================================
# THE DIAGNOSES A RECORD CODES
# ==========================================================================

def test_each_visits_coded_diagnoses_are_read_in_order():
    visits = [{"metadata": {"diagnoses": [{"name": "Vitamin B12 deficiency anaemia"},
                                          {"name": "Gastroesophageal reflux disease"}]}},
              {"metadata": {"diagnoses": [{"name": "Acute gastroenteritis"}]}}]
    assert diagnoses_the_record_codes(visits) == ["Vitamin B12 deficiency anaemia",
                                                  "Gastroesophageal reflux disease",
                                                  "Acute gastroenteritis"]


def test_a_diagnosis_coded_as_a_bare_name_is_read_too():
    assert diagnoses_the_record_codes([{"metadata": {"diagnoses": ["Asthma"]}}]) == ["Asthma"]


@pytest.mark.parametrize("visit", [{}, {"metadata": {}}, {"metadata": {"diagnoses": []}},
                                   {"metadata": {"diagnoses": [{}, {"name": ""}]}},
                                   {"metadata": None}])
def test_a_visit_coding_nothing_contributes_nothing(visit):
    assert diagnoses_the_record_codes([visit]) == []


def test_a_record_with_no_visits_codes_nothing():
    assert diagnoses_the_record_codes([]) == []


# ==========================================================================
# WHAT GROUNDS A PLAN
# ==========================================================================

def test_a_plan_for_a_diagnosis_nothing_holds_is_flagged():
    issue = check_care_plan_lock(a_care_plan(A_DIAGNOSIS_A_PLAN_PRESUPPOSES), a_patient(), [])
    assert issue is not None
    assert A_DIAGNOSIS_A_PLAN_PRESUPPOSES in issue


def test_the_problem_list_grounds_a_plan():
    assert check_care_plan_lock(a_care_plan(A_DIAGNOSIS_A_PLAN_PRESUPPOSES),
                                a_patient(A_DIAGNOSIS_A_PLAN_PRESUPPOSES), []) is None


def test_a_diagnosis_the_record_codes_grounds_a_plan():
    """The fault this covers: the lock read the problem list and not the chart."""
    assert check_care_plan_lock(a_care_plan(A_DIAGNOSIS_A_PLAN_PRESUPPOSES), a_patient(),
                                [A_DIAGNOSIS_A_PLAN_PRESUPPOSES]) is None


def test_the_record_may_code_a_condition_under_its_own_name():
    """A word overlap alone never reads "gonococcal and chlamydial" as the gonorrhoea it is."""
    plan = a_care_plan("Gonorrhea / chlamydia")
    assert check_care_plan_lock(plan, a_patient(), ["Gonococcal and chlamydial co-infection"]) \
        is None


def test_a_sibling_segment_still_grounds_a_plan():
    assert check_care_plan_lock(a_care_plan(A_DIAGNOSIS_A_PLAN_PRESUPPOSES), a_patient(),
                                ["Bipolar disorder, type II"]) is None


def test_grounding_by_something_unrelated_is_no_grounding():
    assert check_care_plan_lock(a_care_plan(A_DIAGNOSIS_A_PLAN_PRESUPPOSES), a_patient("Asthma"),
                                ["Acute gastroenteritis"]) is not None


@pytest.mark.parametrize("discussion", THE_END_OF_LIFE_DISCUSSIONS)
def test_an_end_of_life_discussion_presupposes_no_diagnosis(discussion):
    assert discussion in _CARE_PLAN_SITUATIONAL_EXEMPTIONS
    assert check_care_plan_lock(a_care_plan(discussion), a_patient(), []) is None


# ==========================================================================
# THE CENSUS, AGAINST THE CORPUS
# ==========================================================================

def the_locks_the_corpus_leaves():
    """Every care-plan lock the check still reports on the train cohort."""
    patients = {str(one.get("mrn_no")): one
                for one in read(ROOT / "src" / "data" / "patients.json")}
    emr = read(ROOT / "src" / "data" / "emr.json")
    left = []
    for mrn, record in read(ROOT / "src" / "data" / "session_seeds.json").items():
        if mrn not in patients:
            continue
        coded = diagnoses_the_record_codes(emr.get(mrn) or [])
        patient = a_patient(*(str(one) for one in
                              patients[mrn].get("medical_conditions") or ()))
        for session in record["sessions"]:
            earlier = []
            for segment in session["segments"]:
                if check_care_plan_lock(segment, patient, earlier + coded):
                    left.append((mrn, segment["specific_condition_name"]))
                earlier.append(segment["specific_condition_name"])
    return left


def test_the_check_reports_what_it_was_measured_to_report():
    assert len(the_locks_the_corpus_leaves()) == CARE_PLAN_LOCKS_LEFT


def test_every_lock_left_names_a_concern_rather_than_a_diagnosis():
    """A concern is raised in the conversation; it is not a diagnosis the record withholds."""
    kinds = {getattr(profile_for(condition), "kind", None)
             for _, condition in the_locks_the_corpus_leaves()}
    assert kinds == {ConditionKind.CONCERN}


def test_no_lock_left_names_a_diagnosis_its_own_record_codes():
    patients = {str(one.get("mrn_no")): one
                for one in read(ROOT / "src" / "data" / "patients.json")}
    emr = read(ROOT / "src" / "data" / "emr.json")
    for mrn, condition in the_locks_the_corpus_leaves():
        held = diagnoses_the_record_codes(emr.get(mrn) or [])
        held += [str(one) for one in patients[mrn].get("medical_conditions") or ()]
        assert not [one for one in held if checks.same_condition(condition, one)], \
            f"{mrn}: {condition}"


def test_the_census_adds_up():
    assert (FLAGS_THE_CODED_DIAGNOSES_ANSWER + FLAGS_THE_END_OF_LIFE_DISCUSSIONS_ANSWER
            + CARE_PLAN_LOCKS_LEFT == FLAGS_BEFORE_THE_RECORD_WAS_READ)
