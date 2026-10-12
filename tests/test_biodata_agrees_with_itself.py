"""Settling the places where a patient's biodata contradicts itself."""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from sampling.let_the_biodata_agree_with_itself import (
    A_PREGNANCY_BEHIND_HER,
    MARRIED,
    MEDIUM_LITERACY,
    NOT_APPLICABLE,
    NO_PREGNANCY_AT_ALL,
    WHY_THE_CAMP,
    displacement_given_to,
    settled_for,
    the_literacy_the_record_supports,
    the_marital_status_the_household_implies,
    the_pregnancy_status_for,
)

CLINICAL_CONCEPTS = "High Health Literacy (Familiar with clinical concepts)"


def patient(**fields: Any) -> Dict[str, Any]:
    society = {key: fields.pop(key) for key in
               ("residence_type", "displacement_status", "household_structure", "education_level")
               if key in fields}
    return {"mrn_no": fields.pop("mrn_no", "PT000001"), "sociocultural": society, **fields}


# --- a camp with no displacement behind it

def test_a_camp_resident_is_given_the_displacement_their_place_supplies() -> None:
    who = patient(mrn_no="EV000090", residence_type="IDP / Refugee Camp Settlement")
    assert displacement_given_to(who)
    assert "post-election violence" in who["sociocultural"]["displacement_status"]


def test_a_camp_resident_who_already_has_one_is_left_alone() -> None:
    who = patient(mrn_no="EV000090", residence_type="IDP / Refugee Camp Settlement",
                  displacement_status="Already said")
    assert not displacement_given_to(who)
    assert who["sociocultural"]["displacement_status"] == "Already said"


def test_somebody_who_does_not_live_in_a_camp_is_left_alone() -> None:
    who = patient(mrn_no="EV000090", residence_type="Urban")
    assert not displacement_given_to(who)
    assert "displacement_status" not in who["sociocultural"]


def test_a_camp_resident_this_pass_has_not_read_is_left_alone() -> None:
    who = patient(mrn_no="EV999999", residence_type="IDP / Refugee Camp Settlement")
    assert not displacement_given_to(who)


def test_every_displacement_names_a_cause_and_not_just_a_camp() -> None:
    for mrn, why in WHY_THE_CAMP.items():
        assert len(why) > 40, mrn
        assert why[0].isupper(), mrn
        assert not why.endswith("."), mrn


# --- a marital status the household contradicts

@pytest.mark.parametrize("marital", ["Divorced", "Widowed"])
def test_a_spouse_in_the_household_settles_the_marital_status(marital: str) -> None:
    who = patient(marital_status=marital,
                  household_structure="Lives with his wife, who assists him daily")
    assert the_marital_status_the_household_implies(who)
    assert who["marital_status"] == MARRIED


def test_a_household_with_no_spouse_settles_nothing() -> None:
    who = patient(marital_status="Widowed", household_structure="Lives with his adult son")
    assert not the_marital_status_the_household_implies(who)
    assert who["marital_status"] == "Widowed"


def test_a_married_patient_living_with_a_spouse_is_no_contradiction() -> None:
    who = patient(marital_status=MARRIED, household_structure="Lives with his wife")
    assert not the_marital_status_the_household_implies(who)


# --- a pregnancy status nobody recorded

def test_a_man_with_no_pregnancy_status_gets_not_applicable() -> None:
    who = patient(sex="M", age=47.0, household_structure="Lives with his wife and four children")
    assert the_pregnancy_status_for(who)
    assert who["pregnancy_status"] == NOT_APPLICABLE


def test_a_woman_with_children_in_the_house_has_a_pregnancy_behind_her() -> None:
    who = patient(sex="F", age=34.0, household_structure="Lives with her husband and three children")
    assert the_pregnancy_status_for(who)
    assert who["pregnancy_status"] == A_PREGNANCY_BEHIND_HER


def test_a_woman_with_no_children_in_the_house_has_none() -> None:
    who = patient(sex="F", age=26.0, household_structure="Lives with her sister")
    assert the_pregnancy_status_for(who)
    assert who["pregnancy_status"] == NO_PREGNANCY_AT_ALL


def test_a_pregnancy_status_already_there_is_left_alone() -> None:
    who = patient(sex="F", age=26.0, pregnancy_status="Currently pregnant")
    assert not the_pregnancy_status_for(who)
    assert who["pregnancy_status"] == "Currently pregnant"


# --- clinical vocabulary nothing supplies

def test_clinical_vocabulary_with_no_schooling_comes_down_to_medium() -> None:
    who = patient(health_literacy=CLINICAL_CONCEPTS, age=35.0,
                  consultation_type="Patient querying for self",
                  education_level="Primary Education", occupation="Tailor / seamstress")
    assert the_literacy_the_record_supports(who)
    assert who["health_literacy"] == MEDIUM_LITERACY


def test_clinical_work_supplies_the_vocabulary() -> None:
    who = patient(health_literacy=CLINICAL_CONCEPTS, age=35.0,
                  consultation_type="Patient querying for self",
                  education_level="Primary Education", occupation="Community health worker")
    assert not the_literacy_the_record_supports(who)


def test_a_proxy_speaking_carries_their_own_literacy() -> None:
    who = patient(health_literacy=CLINICAL_CONCEPTS, age=9.0,
                  consultation_type="Mother / Father querying for her child",
                  education_level="Primary Education", occupation="Primary school pupil")
    assert not the_literacy_the_record_supports(who)


def test_a_child_speaking_for_themselves_is_still_a_proxys_literacy() -> None:
    who = patient(health_literacy=CLINICAL_CONCEPTS, age=9.0,
                  consultation_type="Patient querying for self",
                  education_level="Primary Education", occupation="Primary school pupil")
    assert not the_literacy_the_record_supports(who)


def test_a_secondary_education_supplies_it() -> None:
    who = patient(health_literacy=CLINICAL_CONCEPTS, age=35.0,
                  consultation_type="Patient querying for self",
                  education_level="Secondary Education", occupation="Tailor / seamstress")
    assert not the_literacy_the_record_supports(who)


def test_settling_twice_changes_nothing_the_second_time() -> None:
    who = patient(mrn_no="EV000090", residence_type="IDP / Refugee Camp Settlement",
                  sex="M", age=40.0, marital_status="Widowed",
                  household_structure="Lives with his wife")
    assert settled_for(who)
    assert settled_for(who) == {}


# --- the corpus itself

def test_no_camp_resident_is_left_without_a_displacement() -> None:
    for cohort in ("patients.json", "patient_eval.json"):
        for who in json.loads(Path(f"src/data/{cohort}").read_text()):
            society = who.get("sociocultural") or {}
            if "amp" in str(society.get("residence_type") or ""):
                assert society.get("displacement_status"), who["mrn_no"]


def test_no_patient_is_left_without_a_pregnancy_status() -> None:
    for cohort in ("patients.json", "patient_eval.json"):
        for who in json.loads(Path(f"src/data/{cohort}").read_text()):
            assert who.get("pregnancy_status"), who["mrn_no"]
