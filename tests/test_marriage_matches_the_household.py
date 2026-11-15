"""A patient living with a spouse is married, and one whose spouse has died is not.

The reverse reading is here too: a patient filed with a partner whose household says nobody shares
it. That is the half of the predicate `the_household_suits` was missing when a dispersal drew
seventy-five minted patients a household each.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_the_marriage_match_the_household import (
    A_POLYGAMOUS_HOUSEHOLD,
    A_SHARED_HOUSEHOLD,
    HOUSEHOLDS_DENYING_A_PARTNER_THE_RECORD_IS_FILED_WITH,
    MARRIED,
    OF_THOSE_ANOTHER_PASS_READS,
    OF_THOSE_ON_A_MINTED_RECORD,
    OF_THOSE_THE_HOUSEHOLD_EXPLAINS_ITSELF,
    OF_THOSE_WHERE_THE_HOUSEHOLD_MOVES,
    OF_THOSE_WHERE_THE_STATUS_MOVES,
    RAISING_THEM_ALONE,
    THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES,
    WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE,
    is_partnered,
    lives_with_a_spouse,
    settled,
    the_household_denies_the_partner,
)

PATIENT_FILES = ("patients.json", "patient_eval.json")


def every_patient():
    """Every patient in both cohorts."""
    return [patient for name in PATIENT_FILES
            for patient in read(ROOT / "src" / "data" / name)]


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

    standing = {str(patient.get("marital_status")) for patient in every_patient()}
    assert set(WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE.values()) <= standing


def test_every_household_read_by_hand_is_one_the_cohort_already_writes():
    """The same guard on the other roster: a household moves into the corpus's own words."""
    described = {str((patient.get("sociocultural") or {}).get("household_structure"))
                 for patient in every_patient()}
    assert set(THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES.values()) <= described


A_SINGLE_PARENT_HOUSEHOLD = "Single mother living with her three children"


def test_a_household_raising_them_alone_is_read_as_one():
    """"Single mother" says it in words a reading for "single-parent" could not see."""
    assert RAISING_THEM_ALONE.search(A_SINGLE_PARENT_HOUSEHOLD)
    assert RAISING_THEM_ALONE.search("Single-parent household, mother-headed")
    assert not RAISING_THEM_ALONE.search("Lives with her husband and three children")


def test_no_patient_is_partnered_beside_a_household_that_raises_them_alone():
    adrift = [patient["mrn_no"] for patient in every_patient()
              if is_partnered(str(patient.get("marital_status") or ""))
              and RAISING_THEM_ALONE.search(
                  str((patient.get("sociocultural") or {}).get("household_structure") or ""))]
    assert adrift == []


def test_no_patient_is_monogamous_beside_a_household_of_co_wives():
    adrift = [patient["mrn_no"] for patient in every_patient()
              if re.search(r"monogam", str(patient.get("marital_status") or ""), re.I)
              and re.search(r"polygam",
                            str((patient.get("sociocultural") or {}).get("household_structure")
                                or ""), re.I)]
    assert adrift == []


# ==========================================================================
# THE HOUSEHOLD THAT DENIES THE PARTNER
# ==========================================================================

@pytest.mark.parametrize("household", [
    "Lives alone",
    "Lives alone; children live elsewhere",
    "Lives in a rented room alone",
    "Lives with roommate, young professional",
    "Shares a rented apartment with two roommates",
    "Lives in a university hostel",
    "Widow living with her adult daughter and grandchildren",
    "Single-parent household, raising children alone",
])
def test_a_household_nobody_shares_denies_a_marriage(household):
    assert the_household_denies_the_partner(a_patient(MARRIED, household))


@pytest.mark.parametrize("household", [
    # Shares a flat and names the husband in one breath. Three records read this way were the
    # whole of a first reading's over-report.
    "Shares a rented apartment with her husband, nuclear family",
    "Lives with husband and three children",
    # Nobody shares it, and nobody is filed as sharing it either.
    "Lives with her three children; husband deceased",
])
def test_a_household_that_names_the_spouse_denies_nothing(household):
    assert not the_household_denies_the_partner(a_patient(MARRIED, household))


def test_a_boyfriend_beside_a_status_of_cohabiting_is_that_status_said_twice():
    household = "Lives with her boyfriend, no children yet"
    assert the_household_denies_the_partner(a_patient(MARRIED, household))
    assert not the_household_denies_the_partner(
        a_patient("Cohabiting (unmarried partner)", household))


def test_an_unpartnered_patient_is_not_read_by_this_direction():
    """The two directions are separate readings, and only one of them is this predicate's."""
    assert not the_household_denies_the_partner(a_patient("Single", "Lives alone"))


def test_no_patient_is_filed_with_a_partner_their_own_household_denies():
    adrift = sorted(patient["mrn_no"] for patient in every_patient()
                    if the_household_denies_the_partner(patient))
    # The one the household explains itself: married, in a university hostel "away from family",
    # which is the reason for the hostel and for the marriage surviving it.
    assert adrift == ["EV000364"]
    assert len(adrift) == OF_THOSE_THE_HOUSEHOLD_EXPLAINS_ITSELF


def test_the_class_adds_up_to_what_was_measured():
    assert (OF_THOSE_WHERE_THE_STATUS_MOVES + OF_THOSE_WHERE_THE_HOUSEHOLD_MOVES
            + OF_THOSE_ANOTHER_PASS_READS + OF_THOSE_THE_HOUSEHOLD_EXPLAINS_ITSELF
            == HOUSEHOLDS_DENYING_A_PARTNER_THE_RECORD_IS_FILED_WITH)


# The eleven in this class that a dispersal minted beside somebody else's record. Named rather
# than taken from a range, because the roster's first reading found twenty-three more that earlier
# dispersals minted and their numbers interleave with the originals'.
MINTED_BESIDE_SOMEBODY_ELSE = ("PT000650", "PT001476", "PT001478", "PT001484", "PT001486",
                               "PT001487", "PT001489", "PT001493", "PT001520", "PT001521",
                               "PT001526")


def test_the_minted_records_are_the_half_of_the_class_they_were_measured_as():
    assert len(MINTED_BESIDE_SOMEBODY_ELSE) == OF_THOSE_ON_A_MINTED_RECORD
    read_here = set(WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE) | set(THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES)
    # All but the one whose household is wrong about his age as well, read by the other pass.
    assert set(MINTED_BESIDE_SOMEBODY_ELSE) - read_here == {"PT001484"}


def test_the_eval_cohort_moves_into_one_of_its_own_two_brackets():
    """Every eval row takes a bracket the cohort writes, not a sentence written for it."""
    evals = {mrn: household for mrn, household in THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES.items()
             if mrn.startswith("EV") and mrn != "EV000252"}
    assert len(evals) == 16
    assert set(evals.values()) == {A_POLYGAMOUS_HOUSEHOLD, A_SHARED_HOUSEHOLD}


def test_a_co_wife_takes_the_bracket_that_names_the_co_wives():
    for mrn in ("EV000030", "EV000122", "EV000124", "EV000333"):
        assert THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES[mrn] == A_POLYGAMOUS_HOUSEHOLD


def test_the_record_whose_note_says_he_lives_alone_moves_the_status_instead():
    """His own clinic note states it, which outranks both the bracket and the cohort's habit."""
    assert WHAT_THE_HOUSEHOLD_SAYS_THEY_ARE["EV000060"] == "Widowed"
    assert "EV000060" not in THE_HOUSEHOLD_THE_MARRIAGE_IMPLIES
