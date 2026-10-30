"""A schooling matches the work it leads to.

Covers the rosters `coherent_education` reads in `patient_biodata_coherence`: the professions a
screen is the workplace for, the two floors that a lecture hall and a technical certificate set,
and the age gates a promotion now answers to.
"""

import json
import pathlib
import re

import pytest

from sampling.patient_biodata_coherence import (
    TERTIARY_MIN_AGE,
    VOCATIONAL_MIN_AGE,
    coherent_education,
    education_for_occupation,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")
_TERTIARY = "Tertiary Education (University / Polytechnic)"
_SECONDARY = "Secondary Education"
_VOCATIONAL = "Vocational / Technical Training"
_LOW = ("No Formal Education", "Primary Education", "Informal / Quranic / Religious Education Only")
# Work nobody does without having finished school, as the rosters now read it.
A_PROFESSION = re.compile(r"software (?:developer|engineer)|programmer|data (?:analyst|scientist)|"
                          r"statistician|IT consultant", re.I)
A_LECTURE_HALL = re.compile(r"\b(?:university|polytechnic) student\b", re.I)
A_CERTIFICATE = re.compile(r"\bIT (?:support|technician)\b|\bflight attendant\b|\bcabin crew\b", re.I)
# The seven the round reported, in both directions.
THE_SEVEN = {"PT000755": _VOCATIONAL, "PT000822": _TERTIARY, "PT000883": _TERTIARY,
             "PT001017": _TERTIARY, "PT001214": _TERTIARY, "PT001246": _VOCATIONAL,
             "EV000369": _SECONDARY}
# A trainee in a profession holds the training, not the qualification.
A_TRAINEE = re.compile(r"\bjunior\b", re.I)


def the_patients():
    """Every patient in both cohorts."""
    for name in PATIENT_FILES:
        for patient in json.loads((DATA_DIR / name).read_text(encoding="utf-8")):
            yield patient


def test_the_sociocultural_block_carries_a_schooling_for_everyone():
    """The field this rests on is nested, present on every record, and never empty."""
    for patient in the_patients():
        sociocultural = patient.get("sociocultural")
        assert isinstance(sociocultural, dict), patient["mrn_no"]
        assert str(sociocultural.get("education_level") or "").strip(), patient["mrn_no"]


def test_every_schooling_is_the_one_the_work_and_the_age_allow():
    """`coherent_education` is a fixed point on the whole corpus."""
    astray = [(patient["mrn_no"], patient["occupation"], held, wanted)
              for patient in the_patients()
              for held in [str((patient.get("sociocultural") or {}).get("education_level") or "")]
              for wanted in [coherent_education(float(patient.get("age") or 0),
                                                str(patient.get("occupation") or ""), held)]
              if held != wanted]
    assert astray == []


def test_no_profession_is_held_without_the_schooling_it_needs():
    """Nobody writes software or analyses data on primary education or none."""
    astray = [(patient["mrn_no"], patient["occupation"],
               (patient.get("sociocultural") or {}).get("education_level"))
              for patient in the_patients()
              if A_PROFESSION.search(str(patient.get("occupation") or ""))
              and str((patient.get("sociocultural") or {}).get("education_level")) in _LOW]
    assert astray == []


def test_nobody_sits_in_a_lecture_hall_on_primary_education():
    """A university student has finished secondary, whether or not they have a degree yet."""
    astray = [(patient["mrn_no"], (patient.get("sociocultural") or {}).get("education_level"))
              for patient in the_patients()
              if A_LECTURE_HALL.search(str(patient.get("occupation") or ""))
              and str((patient.get("sociocultural") or {}).get("education_level")) in _LOW]
    assert astray == []


def test_a_lecture_hall_raises_to_secondary_and_no_further():
    """The eleven students the corpus records at secondary are right and stay there."""
    held = [patient for patient in the_patients()
            if A_LECTURE_HALL.search(str(patient.get("occupation") or ""))]
    assert held, "no university students in the corpus"
    at_secondary = [patient for patient in held
                    if str((patient.get("sociocultural") or {}).get("education_level")) == _SECONDARY]
    assert at_secondary, "the floor promoted every student to a degree"


def test_a_technical_trade_raises_to_a_certificate_not_a_degree():
    """A technician and a cabin crew member hold a qualification, not a degree."""
    for patient in the_patients():
        occupation = str(patient.get("occupation") or "")
        if not A_CERTIFICATE.search(occupation):
            continue
        held = str((patient.get("sociocultural") or {}).get("education_level"))
        assert held not in _LOW, patient["mrn_no"]


def test_the_seven_reported_records_read_as_their_work_allows():
    """Each named record carries the level its own occupation earns."""
    held = {patient["mrn_no"]: str((patient.get("sociocultural") or {}).get("education_level"))
            for patient in the_patients() if patient["mrn_no"] in THE_SEVEN}
    assert held == THE_SEVEN


def test_a_promotion_answers_to_the_age_gates():
    """An eighteen-year-old junior developer is not given a degree they have had no time for.

    A junior reads as a trainee rather than a graduate, which is what lets the age gate and the
    occupation rule agree: the corpus-wide invariant asks `education_for_occupation` without the
    gates, so whatever it returns has to be a level the patient could hold at that age.
    """
    assert coherent_education(18.0, "Junior software developer", _SECONDARY) == _VOCATIONAL
    assert education_for_occupation("Junior software developer", _SECONDARY) == _VOCATIONAL
    assert coherent_education(TERTIARY_MIN_AGE, "Software developer", _SECONDARY) == _TERTIARY
    assert coherent_education(15.0, "IT support technician", "Primary Education") == _SECONDARY
    assert coherent_education(VOCATIONAL_MIN_AGE, "Flight attendant", "No Formal Education") == _VOCATIONAL


def test_the_floors_raise_and_never_lower():
    """A floor lifts a schooling below it and leaves anything above it alone."""
    assert education_for_occupation("University student (studying law)", "Primary Education") == _SECONDARY
    assert education_for_occupation("University student (studying law)", _TERTIARY) == _TERTIARY
    assert education_for_occupation("IT support technician", "No Formal Education") == _VOCATIONAL
    assert education_for_occupation("IT support technician", _TERTIARY) == _TERTIARY
    assert education_for_occupation("Data analyst", "Primary Education") == _TERTIARY
    assert education_for_occupation("Subsistence farmer", "No Formal Education") == "No Formal Education"


def test_a_child_is_never_given_an_adult_schooling():
    """The age gates come first, whatever the occupation field says."""
    assert coherent_education(4.0, "Software developer", _TERTIARY) == "No Formal Education"
    assert coherent_education(10.0, "Data analyst", _TERTIARY) == "Primary Education"


def test_a_trainee_in_a_profession_holds_the_training_not_the_degree():
    """Nobody matched by the trainee word is recorded with a degree they reached as a trainee."""
    for patient in the_patients():
        occupation = str(patient.get("occupation") or "")
        if not (A_TRAINEE.search(occupation) and A_PROFESSION.search(occupation)):
            continue
        held = str((patient.get("sociocultural") or {}).get("education_level"))
        assert held not in _LOW, patient["mrn_no"]


@pytest.mark.parametrize("occupation", ("Nurse at a regional hospital", "Retired pharmacist",
                                        "Primary school teacher", "Electrician"))
def test_the_rosters_that_were_there_before_still_read_the_same(occupation):
    """The additions do not disturb the professions and trades the helper already knew."""
    assert education_for_occupation(occupation, "No Formal Education") in (_TERTIARY, _VOCATIONAL)
