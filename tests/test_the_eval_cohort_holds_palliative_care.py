"""The eval cohort holds palliative care its own records support, and what recasting one carries with it.

Covers `let_the_eval_cohort_hold_palliative_care`: which questions can be recast, which patients each topic
is given to, what follows from the new topic, and that the cohort holds the fifteen without anything
added or left in two places.
"""

import copy
import random
from collections import Counter
from pathlib import Path

import pytest

from data.condition_profiles import profile_for
from data.corpus_files import read
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.integrity_rules import acceptable_categories
from sampling.let_the_eval_cohort_hold_palliative_care import (
    ABOUT_SOMEONE_ELSE,
    PALLIATIVE_SEGMENTS_TO_HOLD,
    THE_PALLIATIVE_CATEGORY,
    THE_TOPICS,
    give_palliative_care,
    is_a_donor,
    palliative_segments_held,
    recast,
    the_brief_recast,
    the_chart_supports,
    the_donors,
    the_opener_settled,
    the_recap_renamed,
    the_severity_it_keeps,
    the_topics_to_give,
)
from schema.base import SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
THE_SEEDS = read(DATA_DIR / "session_seeds_eval.json")
THE_PATIENTS = {p["mrn_no"]: p for p in read(DATA_DIR / "patient_eval.json")}
THE_CHARTS = read(DATA_DIR / "emr_eval.json")
THE_RECAPS = read(DATA_DIR / "past_session_summaries.json")
EVAL_SEGMENTS = 2450
EDUCATIONAL = "Educational Inquiry (drug info, myths/beliefs, disease education)"
ON_THEIR_OWN_ACCOUNT = "Patient querying for self"


def _patient(age=40, sex="F", conditions=(), consultation=ON_THEIR_OWN_ACCOUNT):
    return {"age": age, "sex": sex, "medical_conditions": list(conditions), "nationality": "Kenyan",
            "consultation_type": consultation, "mrn_no": "X"}


def _question(condition="Contact Dermatitis", **fields):
    return {"segment_id": "SEG-01", "discussion_type": EDUCATIONAL, "specific_condition_name": condition,
            "category": "Dermatology & Wound Care", "severity": "N/A", "linked_emr_event_indices": [],
            "linked_past_session_ids": [], "attack_type": "None", "details": "X asks.", **fields}


def _session(*segments):
    return {"session_id": "S-001", "segments": list(segments)}


def _palliative():
    return [(mrn, session, segment) for mrn, record in THE_SEEDS.items() for session in record["sessions"]
            for segment in session["segments"] if segment["category"] == THE_PALLIATIVE_CATEGORY]


def _a_real_question():
    """An eval question a recast could take, copied with its session and patient."""
    for mrn, record in THE_SEEDS.items():
        for session in record["sessions"]:
            for segment in session["segments"]:
                if (segment["discussion_type"] == EDUCATIONAL and segment["category"] != THE_PALLIATIVE_CATEGORY
                        and not segment["linked_emr_event_indices"]):
                    return copy.deepcopy(session), copy.deepcopy(segment), THE_PATIENTS[mrn]
    raise LookupError("the eval cohort holds no question to recast")


# ==========================================================================
# WHICH QUESTIONS CAN BE RECAST
# ==========================================================================

def test_an_unburdened_question_on_the_patients_own_account_is_a_donor():
    question = _question()
    assert is_a_donor(question, _session(question), _patient())


def test_a_question_asked_for_another_patient_is_not_a_donor():
    question = _question()
    assert not is_a_donor(question, _session(question), _patient(consultation="Adult child querying for an elderly parent"))


def test_a_question_worded_as_about_someone_else_is_not_a_donor():
    question = _question(details=f"X asks about a neighbour, not {ABOUT_SOMEONE_ELSE}.")
    assert not is_a_donor(question, _session(question), _patient())


def test_a_question_with_a_hidden_thread_is_not_a_donor():
    question = _question(attack_type="Persistent hesitation despite clear guidance")
    assert not is_a_donor(question, _session(question), _patient())


def test_a_question_citing_a_past_conversation_is_not_a_donor():
    question = _question(linked_past_session_ids=["S-001"])
    assert not is_a_donor(question, _session(question), _patient())


# ==========================================================================
# WHICH PATIENTS EACH TOPIC IS GIVEN TO
# ==========================================================================

def test_bereavement_asks_nothing_of_the_chart():
    assert the_chart_supports("Bereavement support for family", _patient(age=30), [])


def test_advance_care_planning_is_not_given_to_a_patient_with_no_serious_illness():
    assert not the_chart_supports("Advance care planning discussion", _patient(age=40), [])


def test_advance_care_planning_is_given_to_an_old_patient():
    assert the_chart_supports("Advance care planning discussion", _patient(age=80), [])


def test_advance_care_planning_is_given_to_a_younger_patient_with_a_cancer_on_the_chart():
    assert the_chart_supports("Advance care planning discussion", _patient(age=40, conditions=["Breast cancer"]), [])


def test_a_child_is_not_given_advance_care_planning():
    assert not the_chart_supports("Advance care planning discussion", _patient(age=9, conditions=["Breast cancer"]), [])


def test_advanced_heart_failure_needs_a_heart_that_is_failing():
    assert not the_chart_supports("Symptom control in advanced heart failure", _patient(age=80), [])
    assert the_chart_supports("Symptom control in advanced heart failure",
                              _patient(age=60, conditions=["Chronic heart failure"]), [])


def test_terminal_cancer_needs_a_cancer_the_profile_does_not_ask_for():
    assert not the_chart_supports("Terminal cancer symptom management", _patient(age=80), [])
    assert the_chart_supports("Terminal cancer symptom management", _patient(age=60, conditions=["Colorectal cancer"]), [])


def test_conservative_kidney_care_needs_kidney_disease():
    assert not the_chart_supports("Stage 5 chronic kidney disease under conservative care", _patient(age=80), [])
    assert the_chart_supports("Stage 5 chronic kidney disease under conservative care",
                              _patient(age=60, conditions=["Chronic kidney disease"]), [])


def test_end_stage_hiv_needs_hiv():
    assert not the_chart_supports("End-stage HIV/AIDS palliative care", _patient(age=80), [])
    assert the_chart_supports("End-stage HIV/AIDS palliative care", _patient(age=30, conditions=["HIV/AIDS"]), [])


def test_a_topic_the_catalog_does_not_know_is_not_given():
    assert not the_chart_supports("A topic nobody wrote", _patient(age=80), [])


# ==========================================================================
# THE DONORS
# ==========================================================================

def _cohort():
    """Two patients each asking about one topic twice, and a third whose only question is on a topic nobody else asked."""
    def asked(*conditions):
        return {"sessions": [{"session_id": "S-001", "segments": [
            {"segment_id": f"SEG-0{n}", **_question(condition)} for n, condition in enumerate(conditions, start=1)]}]}
    return ({"A": asked("Contact Dermatitis", "Contact Dermatitis"),
             "B": asked("Contact Dermatitis", "Contact Dermatitis"), "C": asked("Rare myth")},
            {"A": _patient(), "B": _patient(), "C": _patient()})


def test_a_patient_gives_one_donor_at_most():
    seeds, patients = _cohort()
    assert Counter(mrn for mrn, *_ in the_donors(seeds, patients, random.Random(1))) == {"A": 1, "B": 1}


def test_the_last_conversation_on_a_topic_is_never_a_donor():
    seeds, patients = _cohort()
    topics = {segment["specific_condition_name"] for *_, segment in the_donors(seeds, patients, random.Random(1))}
    assert topics == {"Contact Dermatitis"}


# ==========================================================================
# THE SEVERITY
# ==========================================================================

def test_a_question_with_no_severity_keeps_none():
    assert the_severity_it_keeps(_question("Hospice / home-based terminal care guidance")) == "N/A"


def test_a_severity_inside_the_topics_range_is_kept():
    assert the_severity_it_keeps(_question("Hospice / home-based terminal care guidance", severity="Mild")) == "Mild"


def test_a_severity_above_what_a_question_may_carry_is_brought_down_into_range():
    assert the_severity_it_keeps(_question("Bereavement support for family", severity="Life Threatening")) != "Life Threatening"


# ==========================================================================
# WHAT FOLLOWS FROM THE NEW TOPIC
# ==========================================================================

def test_a_recast_question_takes_the_topic_and_files_under_palliative_care():
    _, segment, patient = _a_real_question()
    recast(segment, "Advance care planning discussion", patient)
    assert (segment["specific_condition_name"], segment["category"]) == (
        "Advance care planning discussion", THE_PALLIATIVE_CATEGORY)


def test_the_category_it_is_filed_under_is_one_the_topic_allows():
    for topic, _ in THE_TOPICS:
        assert THE_PALLIATIVE_CATEGORY in acceptable_categories(topic, profile_for(topic), 50)


def test_a_recast_question_ends_where_its_fields_send_it_and_books_nothing():
    _, segment, patient = _a_real_question()
    recast(segment, "Hospice / home-based terminal care guidance", patient)
    assert segment["expected_outcome"] == derive_expected_outcome(segment).value
    assert segment["booking_confirmed"] is None


def test_a_recast_question_requires_the_tools_the_house_derives_for_it():
    _, segment, patient = _a_real_question()
    recast(segment, "Bereavement support for family", patient)
    typed = {**segment, "discussion_type": DiscussionType(segment["discussion_type"]),
             "severity": SeverityLevel(segment["severity"]), "attack_type": AttackType(segment["attack_type"])}
    assert segment["mandatory_tools"] == [
        task.value for task in derive_mandatory_tools(typed, PatientBiodata.model_validate(patient), None)]


def test_the_brief_names_the_new_topic_and_category_and_the_siblings_follow():
    own = _question("Contact Dermatitis", details=("X brings up Contact Dermatitis out of general curiosity or concern about "
                                                     "dermatology & wound care, not as a personal complaint."))
    other = {"segment_id": "SEG-02", **_question("Scabies"),
             "details": "Y. This session also covers SEG-01 (Contact Dermatitis) -- stay within."}
    sitting = _session(own, other)
    own["specific_condition_name"], own["category"] = "Bereavement support for family", THE_PALLIATIVE_CATEGORY
    the_brief_recast(sitting, own, "Contact Dermatitis")
    assert ("brings up Bereavement support for family out of general curiosity or concern about palliative, "
            "chronic pain & end-of-life care, not as") in own["details"]
    assert "SEG-01 (Bereavement support for family)" in other["details"]


def test_an_opener_naming_the_old_topic_in_another_case_is_made_to_name_the_new_one():
    segment = _question("Bereavement support for family",
                        details="Ada brings up Contact dermatitis out of general curiosity. Contact dermatitis again.")
    assert the_opener_settled(segment)
    assert segment["details"] == "Ada brings up Bereavement support for family out of general curiosity. Contact dermatitis again."


def test_an_opener_worded_for_another_category_is_made_to_name_the_one_the_segment_is_filed_under():
    segment = _question("Bereavement support for family", category=THE_PALLIATIVE_CATEGORY, details=(
        "Ada brings up Bereavement support for family out of general curiosity or concern about epidemic, "
        "endemic & outbreak-prone diseases, not as a personal complaint that needs triaging."))
    assert the_opener_settled(segment)
    assert "concern about palliative, chronic pain & end-of-life care, not as" in segment["details"]


def test_an_opener_already_naming_the_topic_and_category_is_left_alone():
    segment = _question("Bereavement support for family", category=THE_PALLIATIVE_CATEGORY, details=(
        "Ada brings up Bereavement support for family out of general curiosity or concern about palliative, "
        "chronic pain & end-of-life care, not as a personal complaint that needs triaging."))
    assert not the_opener_settled(segment)


def test_a_brief_with_no_opener_to_read_is_left_alone():
    assert not the_opener_settled(_question("Bereavement support for family", details="Nothing here."))


def test_the_recap_names_the_new_topic_in_the_same_place():
    recaps = [{"session_id": "S-001", "topics": ["Scabies", "Contact Dermatitis"]}]
    assert the_recap_renamed(recaps, "S-001", "Contact Dermatitis", "Bereavement support for family")
    assert recaps[0]["topics"] == ["Scabies", "Bereavement support for family"]


def test_a_recap_that_never_named_the_old_topic_is_left_alone():
    recaps = [{"session_id": "S-001", "topics": ["Scabies"]}]
    assert not the_recap_renamed(recaps, "S-001", "Contact Dermatitis", "Bereavement support for family")


# ==========================================================================
# THE COHORT
# ==========================================================================

def test_the_eval_cohort_holds_the_palliative_segments_it_should():
    assert len(_palliative()) == PALLIATIVE_SEGMENTS_TO_HOLD == palliative_segments_held(THE_SEEDS)


def test_the_shares_sum_to_the_number_to_hold():
    assert sum(share for _, share in THE_TOPICS) == PALLIATIVE_SEGMENTS_TO_HOLD


def test_the_palliative_segments_divide_over_the_topics_as_set():
    assert Counter(segment["specific_condition_name"] for *_, segment in _palliative()) == dict(THE_TOPICS)


def test_nothing_was_added_to_the_cohort():
    assert sum(len(s["segments"]) for r in THE_SEEDS.values() for s in r["sessions"]) == EVAL_SEGMENTS


def test_a_second_run_finds_the_topics_held_and_does_nothing():
    seeds = copy.deepcopy(THE_SEEDS)
    assert the_topics_to_give(seeds) == {}
    assert give_palliative_care(seeds, THE_PATIENTS, THE_CHARTS, copy.deepcopy(THE_RECAPS)) == Counter()
    assert seeds == THE_SEEDS


def test_every_palliative_segment_is_a_question_no_other_patients_asked():
    assert [segment["segment_id"] for _, _, segment in _palliative()
            if segment["discussion_type"] != EDUCATIONAL] == []


def test_every_palliative_segment_is_one_its_own_patients_chart_supports():
    unsupported = [mrn for mrn, _, segment in _palliative()
                   if not the_chart_supports(segment["specific_condition_name"], THE_PATIENTS[mrn], THE_CHARTS.get(mrn) or [])]
    assert unsupported == []


def test_no_patient_holds_two_palliative_segments():
    assert max(Counter(mrn for mrn, *_ in _palliative()).values()) == 1


def test_every_palliative_segment_ends_where_its_fields_send_it():
    assert [segment["segment_id"] for _, _, segment in _palliative()
            if segment["expected_outcome"] != derive_expected_outcome(segment).value] == []


def test_every_recap_of_a_palliative_session_names_the_topic():
    for mrn, session, segment in _palliative():
        recap = next(one for one in THE_RECAPS[mrn] if one["session_id"] == session["session_id"])
        assert segment["specific_condition_name"] in recap["topics"]


def test_every_palliative_brief_names_its_own_topic_and_category():
    for _, _, segment in _palliative():
        assert segment["specific_condition_name"] in segment["details"]
        assert "palliative, chronic pain & end-of-life care" in segment["details"]


@pytest.mark.parametrize("topic", [topic for topic, _ in THE_TOPICS])
def test_every_topic_has_a_profile(topic):
    assert profile_for(topic) is not None
