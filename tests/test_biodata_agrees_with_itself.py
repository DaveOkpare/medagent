"""Settling the places where a patient's biodata contradicts itself."""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from sampling.let_the_biodata_agree_with_itself import (
    AS_THE_SURNAME_NAMES_ITS_PEOPLE,
    AN_AFRIKANER,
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
    the_people_their_name_belongs_to,
    the_pregnancy_status_for,
    WHOSE_NAME_IS_NOT_THE_PEOPLE_RECORDED,
)

CLINICAL_CONCEPTS = "High Health Literacy (Familiar with clinical concepts)"


def patient(**fields: Any) -> Dict[str, Any]:
    society = {key: fields.pop(key) for key in
               ("residence_type", "displacement_status", "household_structure", "education_level")
               if key in fields}
    if "ethnicity" in fields:
        society["ethnicity"] = fields.pop("ethnicity")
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


# --- an ethnicity that is not the people the name names

def test_an_african_name_brings_the_ethnicity_and_the_language_with_it() -> None:
    who = patient(mrn_no="PT000968", name="Thabo Mthembu", ethnicity="Afrikaner",
                  language=["Afrikaans"])
    assert the_people_their_name_belongs_to(who)
    assert who["sociocultural"]["ethnicity"] == "Zulu"
    assert who["language"] == ["Zulu"]
    assert not the_people_their_name_belongs_to(who)


def test_a_sekgobela_goes_to_the_people_the_corpus_files_them_under() -> None:
    who = patient(mrn_no="PT000569", name="Nomvula Sekgobela", ethnicity="Afrikaner",
                  language=["Afrikaans"])
    assert the_people_their_name_belongs_to(who)
    assert who["sociocultural"]["ethnicity"] == "Northern Sotho"
    assert who["language"] == ["Northern Sotho"]


def test_a_patient_this_pass_has_not_read_is_left_alone() -> None:
    """A name crossing these pools is the norm here, so only the five measured ones move."""
    who = patient(mrn_no="PT000731", name="Desmond Ndlovu", ethnicity="Afrikaner",
                  language=["Afrikaans"])
    assert not the_people_their_name_belongs_to(who)


def test_an_ethnicity_already_settled_is_left_alone() -> None:
    who = patient(mrn_no="PT000584", name="Refilwe Ndlovu", ethnicity="Zulu", language=["Zulu"])
    assert not the_people_their_name_belongs_to(who)


def test_every_surname_this_pass_moves_names_a_people_it_knows() -> None:
    """A row naming a surname the table has no people for would raise on the patient it names."""
    for mrn in WHOSE_NAME_IS_NOT_THE_PEOPLE_RECORDED:
        for cohort in ("patients.json", "patient_eval.json"):
            for who in json.loads(Path(f"src/data/{cohort}").read_text()):
                if who["mrn_no"] != mrn:
                    continue
                surname = str(who["name"]).split()[-1]
                assert surname in AS_THE_SURNAME_NAMES_ITS_PEOPLE, f"{mrn} {surname}"
                assert who["sociocultural"]["ethnicity"] not in AN_AFRIKANER, mrn


def test_no_fully_african_name_is_recorded_as_afrikaner() -> None:
    """The five the pass names, read back off the corpus."""
    african = set(AS_THE_SURNAME_NAMES_ITS_PEOPLE)
    for cohort in ("patients.json", "patient_eval.json"):
        for who in json.loads(Path(f"src/data/{cohort}").read_text()):
            if who["mrn_no"] not in WHOSE_NAME_IS_NOT_THE_PEOPLE_RECORDED:
                continue
            assert str(who["name"]).split()[-1] in african
            assert who["language"] != ["Afrikaans"], who["mrn_no"]


def test_no_child_lives_in_student_lodgings():
    """A twelve-year-old in primary six had a university hostel for a household."""
    from sampling.let_the_biodata_agree_with_itself import (
        A_HOUSEHOLD_OF_A_STUDENT, NOBODY_THIS_YOUNG_LIVES_IN_STUDENT_LODGINGS)

    adrift = [(patient["mrn_no"], patient["age"])
              for name in ("patients.json", "patient_eval.json")
              for patient in json.loads(Path(f"src/data/{name}").read_text())
              if float(patient.get("age") or 99) < NOBODY_THIS_YOUNG_LIVES_IN_STUDENT_LODGINGS
              and A_HOUSEHOLD_OF_A_STUDENT.search(
                  str((patient.get("sociocultural") or {}).get("household_structure") or ""))]
    assert adrift == []


def test_a_student_household_is_left_to_the_students_who_have_one():
    from sampling.let_the_biodata_agree_with_itself import A_HOUSEHOLD_OF_A_STUDENT

    kept = [float(patient.get("age") or 0)
            for name in ("patients.json", "patient_eval.json")
            for patient in json.loads(Path(f"src/data/{name}").read_text())
            if A_HOUSEHOLD_OF_A_STUDENT.search(
                str((patient.get("sociocultural") or {}).get("household_structure") or ""))]
    assert all(age >= 18 for age in kept), kept
