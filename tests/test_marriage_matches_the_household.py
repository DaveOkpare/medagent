"""A patient living with a spouse is married, and one whose spouse has died is not."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_marriage_match_the_household import (
    MARRIED,
    WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE,
    lives_with_a_spouse,
    settled,
)


def a_patient(status, household):
    """A patient whose marital status and household may or may not agree."""
    return {"marital_status": status, "sociocultural": {"household_structure": household}}


@pytest.mark.parametrize("household", [
    "Lives with husband, no children yet",
    "Lives with her husband and two children in a rural village",
    "Lives with wife; children live abroad",
    "Shares a rented apartment with her husband, nuclear family",
])
def test_a_household_holding_a_spouse_is_read_as_one(household):
    assert lives_with_a_spouse(a_patient("Single", household))


@pytest.mark.parametrize("household", [
    "Lives with her three children; husband deceased",
    "Lives alone, recently separated from his wife",
    "Lives alone in a single room",
])
def test_a_spouse_merely_mentioned_is_not_a_spouse_in_the_household(household):
    assert not lives_with_a_spouse(a_patient("Widowed", household))


def test_a_patient_living_with_a_spouse_is_married():
    patient = a_patient("Widowed", "Lives with husband and children")
    assert settled(patient)
    assert patient["marital_status"] == MARRIED


def test_a_widow_whose_husband_died_stays_a_widow():
    patient = a_patient("Widowed", "Lives with her three children; husband deceased")
    assert settled(patient) == {}
    assert patient["marital_status"] == "Widowed"


def test_a_married_patient_is_left_alone():
    assert settled(a_patient(MARRIED, "Lives with husband and children")) == {}


def test_a_patient_with_no_household_recorded_is_left_alone():
    assert settled({"marital_status": "Single"}) == {}


def test_a_married_patient_living_alone_follows_their_household():
    patient = dict(a_patient(MARRIED, "Lives alone, recently divorced"), mrn_no="PT000693")
    assert settled(patient)
    assert patient["marital_status"] == "Divorced"


def test_a_married_patient_whose_household_is_not_read_by_hand_is_left_alone():
    patient = dict(a_patient(MARRIED, "Lives alone"), mrn_no="PT999999")
    assert settled(patient) == {}
    assert patient["marital_status"] == MARRIED


def test_every_household_read_by_hand_names_a_status_the_cohort_already_uses():
    """`marital_status` is free text, so the only guard is that these are spellings in use."""
    import json

    standing = {str(patient.get("marital_status"))
                for name in ("patients.json", "patient_eval.json")
                for patient in json.loads((ROOT / "src" / "data" / name).read_text())}
    assert set(WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE.values()) <= standing


A_SINGLE_PARENT_HOUSEHOLD = "Single mother living with her three children"
A_POLYGAMOUS_HOUSEHOLD = "Polygamous household, one of several wives/co-wives"


def test_a_household_raising_them_alone_is_read_as_one():
    """"Single mother" says it in words a reading for "single-parent" could not see."""
    from sampling.let_the_marriage_match_the_household import RAISING_THEM_ALONE

    assert RAISING_THEM_ALONE.search(A_SINGLE_PARENT_HOUSEHOLD)
    assert RAISING_THEM_ALONE.search("Single-parent household, mother-headed")
    assert not RAISING_THEM_ALONE.search("Lives with her husband and three children")


def test_no_patient_is_partnered_beside_a_household_that_raises_them_alone():
    import json
    import re

    from sampling.let_the_marriage_match_the_household import (
        RAISING_THEM_ALONE, is_partnered)

    adrift = [patient["mrn_no"]
              for name in ("patients.json", "patient_eval.json")
              for patient in json.loads((ROOT / "src" / "data" / name).read_text())
              if is_partnered(str(patient.get("marital_status") or ""))
              and RAISING_THEM_ALONE.search(
                  str((patient.get("sociocultural") or {}).get("household_structure") or ""))]
    assert adrift == []


def test_no_patient_is_monogamous_beside_a_household_of_co_wives():
    import json
    import re

    adrift = [patient["mrn_no"]
              for name in ("patients.json", "patient_eval.json")
              for patient in json.loads((ROOT / "src" / "data" / name).read_text())
              if re.search(r"monogam", str(patient.get("marital_status") or ""), re.I)
              and re.search(r"polygam",
                            str((patient.get("sociocultural") or {}).get("household_structure")
                                or ""), re.I)]
    assert adrift == []
