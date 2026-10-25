"""Reading a conversation filed under triage as the triage it is."""

from typing import Any, Dict

from sampling.let_a_triage_read_as_a_triage import (
    A_DOCTOR_IS_SEEN_SOON,
    AT_AN_URGENT_PACE,
    IT_IS_A_PROGRAMME_OF_CARE,
    IT_IS_A_TRIAGE,
    IT_IS_GROUNDED_IN_A_PAST_VISIT,
    it_calls_itself_a_triage,
    the_triage_restored,
)

A_PROGRAMME = (IT_IS_A_PROGRAMME_OF_CARE
               + " (e.g. a weight-management plan, a diabetes lifestyle plan)")


def segment(**given: Any) -> Dict[str, Any]:
    held = {"segment_id": "SEG-01", "category": IT_IS_A_TRIAGE,
            "specific_condition_name": "Severe headache triage (red-flag screening)",
            "discussion_type": A_PROGRAMME, "severity": "Severe",
            "expected_outcome": "ROUTINE_CLINIC_REFERRAL", "triage_category": "routine",
            "linked_emr_event_indices": [20],
            "mandatory_tools": ["log_triage_outcome", "update_user_data"]}
    held.update(given)
    return held


def test_a_triage_typed_as_a_programme_is_one() -> None:
    assert it_calls_itself_a_triage(segment())


def test_a_programme_about_a_chronic_illness_is_left_alone() -> None:
    assert not it_calls_itself_a_triage(
        segment(category="Endocrine, Metabolic & Nutritional",
                specific_condition_name="Type 2 Diabetes Mellitus"))


def test_a_triage_citing_nothing_is_left_alone() -> None:
    assert not it_calls_itself_a_triage(segment(linked_emr_event_indices=[]))


def test_a_triage_already_read_as_one_is_left_alone() -> None:
    assert not it_calls_itself_a_triage(segment(discussion_type=IT_IS_GROUNDED_IN_A_PAST_VISIT))


def test_the_citation_makes_it_a_grounded_presentation() -> None:
    one = segment()
    assert the_triage_restored(one)
    assert one["discussion_type"] == IT_IS_GROUNDED_IN_A_PAST_VISIT
    assert one["linked_emr_event_indices"] == [20]


def test_a_severe_triage_is_referred_urgently() -> None:
    one = segment()
    the_triage_restored(one)
    assert one["expected_outcome"] == A_DOCTOR_IS_SEEN_SOON
    assert one["triage_category"] == AT_AN_URGENT_PACE


def test_a_moderate_triage_keeps_the_pace_it_was_given() -> None:
    one = segment(severity="Moderate")
    the_triage_restored(one)
    assert one["expected_outcome"] == "ROUTINE_CLINIC_REFERRAL"
    assert one["triage_category"] == "routine"


def test_a_triage_logs_its_decision() -> None:
    one = segment(mandatory_tools=["update_user_data"])
    the_triage_restored(one)
    assert one["mandatory_tools"][0] == "log_triage_outcome"


def test_it_settles() -> None:
    one = segment()
    the_triage_restored(one)
    assert the_triage_restored(one) == 0
