"""A stand-in speaker is named under one key, fits the record of the patient, and is there where needed.

Covers `let_a_stand_in_speaker_be_named_once_and_fit_their_patient`: how two disagreeing stand-ins resolve,
the record rules for each kind of relative, pronoun repair, the new stand-in an unconscious dispatch needs,
idempotence, and that no stored stand-in is left under the old key or beside a wrong relative.
"""

import copy
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_a_stand_in_speaker_be_named_once_and_fit_their_patient import (
    ADULT_CHILD,
    BYSTANDER,
    COHORT_FILES,
    NEIGHBOUR,
    PARENT,
    SPOUSE,
    a_spouse_of,
    an_agreeing,
    fits_the_record,
    in_the_patients_pronouns,
    is_dispatched_unconscious_and_typing,
    kind_named_by,
    segment_settled,
    the_one_speaker,
    the_stand_in_for,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SELF = "Patient querying for self"
PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"


def _patient(**fields):
    return {"mrn_no": "PT1", "age": 40.0, "sex": "M", "marital_status": "Married", "consultation_type": SELF,
            "sociocultural": {"household_structure": "Lives with wife and two children"}, **fields}


def _household(patient, household):
    return {**patient, "sociocultural": {"household_structure": household}}


def _speaker(kind, relationship, because="he is fitting and has not come round"):
    return {"consultation_type": kind, "relationship": relationship, "because": because}


def _dispatch(conscious=False, discussion=PRESENTATION, condition="Organophosphate (pesticide) poisoning"):
    return {"segment_id": "SEG-01", "specific_condition_name": condition, "discussion_type": discussion,
            "emergency_escalation": {"escalation_route": "DISPATCH_REQUESTED",
                                     "expected_dispatch_payload": {"patient_status": {"conscious": conscious}}}}


# ==========================================================================
# WHAT THE RECORD ALLOWS
# ==========================================================================

@pytest.mark.parametrize("marital_status, allowed", [("Married", True), ("Cohabiting, not formally married", True),
                                                     ("Widowed", False), ("Divorced", False), ("Single", False),
                                                     ("Single mother (never married)", False)])
def test_a_spouse_needs_a_partnered_patient(marital_status, allowed):
    patient = _patient(marital_status=marital_status)
    assert fits_the_record(_speaker(SPOUSE, "his wife"), patient) is allowed


def test_a_wife_is_not_a_woman_patients_spouse_and_a_husband_is_not_a_mans():
    assert not fits_the_record(_speaker(SPOUSE, "her husband"), _patient())
    assert not fits_the_record(_speaker(SPOUSE, "his wife"), _patient(sex="F"))
    assert fits_the_record(_speaker(SPOUSE, "their partner"), _patient())


def test_a_mother_speaks_for_a_child_and_for_a_young_adult_who_lives_with_family_only():
    parent = _speaker(PARENT, "his mother")
    assert fits_the_record(parent, _patient(age=14.0))
    assert fits_the_record(parent, _household(_patient(age=32.0, marital_status="Single"), "Lives with family in a shared household"))
    assert not fits_the_record(parent, _household(_patient(age=60.0), "Lives with wife"))


def test_an_adult_child_needs_an_older_patient_whose_children_are_near():
    child = _speaker(ADULT_CHILD, "his adult daughter")
    assert fits_the_record(child, _household(_patient(age=72.0), "Lives with adult children who help provide care"))
    assert not fits_the_record(child, _household(_patient(age=72.0), "Lives with his wife; children live abroad"))
    assert not fits_the_record(child, _patient(age=35.0))


def test_a_neighbour_or_a_bystander_always_fits():
    assert fits_the_record(_speaker(NEIGHBOUR, "a neighbour who was with them"), _patient(marital_status="Widowed"))
    assert fits_the_record(_speaker(BYSTANDER, "a bystander who was there"), _patient(age=3.0))


def test_a_polygamous_wife_has_a_co_wife_and_an_unmarried_couple_a_partner():
    polygamous = _household(_patient(sex="F"), "Polygamous household, one of several wives/co-wives")
    assert a_spouse_of(polygamous) == "a co-wife in the compound"
    assert a_spouse_of(_patient(marital_status="Cohabiting, not formally married")) == "his partner"
    assert a_spouse_of(_patient(sex="F")) == "her husband"


# ==========================================================================
# TWO STAND-INS BECOME ONE
# ==========================================================================

def test_the_specific_wording_wins_where_both_are_the_same_kind():
    first = _speaker(SPOUSE, "their partner", "the patient is not able to answer")
    second = _speaker(SPOUSE, "his wife")
    chosen = the_one_speaker(first, second, _patient(), "Status Epilepticus")
    assert (chosen["relationship"], chosen["because"]) == ("his wife", "he is fitting and has not come round")


def test_the_one_the_record_allows_wins_over_the_one_it_does_not():
    widow = _household(_patient(sex="F", marital_status="Widowed"), "Lives with her three children; husband deceased")
    husband = _speaker(SPOUSE, "her husband")
    bystander = _speaker(BYSTANDER, "a bystander who was there", "she has lost her speech")
    assert the_one_speaker(husband, bystander, widow, "Stroke") == bystander


def test_a_household_that_holds_the_relative_wins_over_a_bystander():
    neighbour = _speaker(NEIGHBOUR, "a neighbour who was with them")
    wife = _speaker(SPOUSE, "his wife")
    assert the_one_speaker(neighbour, wife, _patient(), "Stroke")["relationship"] == "his wife"


def test_where_the_household_holds_neither_the_seeds_own_stand_in_stands():
    workmate = _speaker(BYSTANDER, "a workmate who was with them", "the patient collapsed at work and has not come round")
    wife = _speaker(SPOUSE, "his wife")
    patient = _household(_patient(), "Head of household, several dependents")
    assert the_one_speaker(workmate, wife, patient, "Head injury")["relationship"] == "a workmate who was with them"


def test_a_stand_in_that_fits_nobody_gives_none_so_the_household_is_asked():
    widow = _patient(sex="F", marital_status="Widowed")
    assert the_one_speaker(_speaker(SPOUSE, "her husband"), None, widow, "Stroke") is None


def test_a_pronoun_of_the_wrong_sex_is_corrected():
    assert in_the_patients_pronouns("her adult daughter, who was with her", _patient()) == "his adult daughter, who was with him"
    assert in_the_patients_pronouns("a neighbour who was with him", _patient(sex="F")) == "a neighbour who was with her"
    assert in_the_patients_pronouns("a neighbour who was with them", _patient()) == "a neighbour who was with them"


def test_a_generic_relation_and_reason_are_named_for_this_patient():
    generic = _speaker(SPOUSE, "their partner", "they are too drowsy to answer questions")
    settled = an_agreeing(generic, _patient(), "Severe Sepsis / Septic Shock")
    assert settled["relationship"] == "his wife"
    assert "they" not in settled["because"].split() and settled["because"].startswith("he ")


def test_a_relative_named_in_the_wording_sets_the_kind_where_the_patient_fits_it():
    bystander = _speaker(BYSTANDER, "her adult daughter, who was with her")
    older = _household(_patient(age=53.0), "Lives with adult children who help provide care")
    assert an_agreeing(bystander, older, "Stroke")["consultation_type"] == ADULT_CHILD
    assert kind_named_by("a neighbour who was with them") is None


# ==========================================================================
# A NEW STAND-IN
# ==========================================================================

def test_a_patient_typing_through_an_unconscious_dispatch_is_the_fault():
    assert is_dispatched_unconscious_and_typing(_dispatch(), _patient())
    assert not is_dispatched_unconscious_and_typing(_dispatch(conscious=True), _patient())
    assert not is_dispatched_unconscious_and_typing(_dispatch(), _patient(consultation_type="Spouse or partner querying for the patient"))


def test_a_guideline_question_is_not_a_presentation_of_the_askers_own_body():
    question = "Question Whose Safe Answer Specifically Requires Consulting a Treatment Guideline/Protocol"
    assert not is_dispatched_unconscious_and_typing(_dispatch(discussion=question), _patient())


def test_a_stand_in_is_given_from_the_household_in_the_words_of_the_illness():
    segment = _dispatch()
    assert segment_settled(segment, _patient()) == "given a stand-in beside an unconscious dispatch"
    assert segment["speaker"] == _speaker(SPOUSE, "his wife", "he is drowsy and not responding properly since swallowing it")


@pytest.mark.parametrize("patient, kind", [
    (_patient(age=9.0, marital_status="Single (minor)"), PARENT),
    (_household(_patient(age=70.0, marital_status="Widowed"), "Lives with adult children who help provide care"), ADULT_CHILD),
    (_household(_patient(age=24.0, marital_status="Single"), "Lives in a university hostel"), NEIGHBOUR),
    (_household(_patient(age=30.0, marital_status="Single"), "Lives with family in a shared household"), BYSTANDER),
])
def test_the_household_decides_who_is_with_them(patient, kind):
    assert the_stand_in_for(patient)[0] == kind


def test_a_segment_settled_is_settled_again_by_nothing():
    segment = _dispatch()
    segment_settled(segment, _patient())
    again = copy.deepcopy(segment)
    assert segment_settled(again, _patient()) is None and again == segment


def test_the_old_key_is_dropped_wherever_a_stand_in_is_named():
    segment = {**_dispatch(conscious=True), "segment_speaker": _speaker(SPOUSE, "his wife")}
    assert segment_settled(segment, _patient()) == "stand-in moved to `speaker`"
    assert "segment_speaker" not in segment and segment["speaker"]["relationship"] == "his wife"


def test_a_segment_with_no_stand_in_and_nothing_to_report_is_left_alone():
    segment = _dispatch(conscious=True)
    assert segment_settled(segment, _patient()) is None and "speaker" not in segment


# ==========================================================================
# THE CORPUS
# ==========================================================================

@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_stored_stand_in_is_unsettled(cohort):
    seeds, people = _cohort(cohort)
    unsettled = [(mrn, sitting["session_id"], segment["segment_id"])
                 for mrn, record in seeds.items() for sitting in record["sessions"]
                 for segment in sitting["segments"]
                 if segment_settled(copy.deepcopy(segment), people[mrn])]
    assert unsettled == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_stored_stand_in_fits_the_record(cohort):
    seeds, people = _cohort(cohort)
    misfits = [(mrn, segment["segment_id"]) for mrn, record in seeds.items() for sitting in record["sessions"]
               for segment in sitting["segments"]
               if segment.get("speaker") and not fits_the_record(segment["speaker"], people[mrn])]
    assert misfits == []
