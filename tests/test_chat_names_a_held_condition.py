"""Stopping a conversation crediting a patient with a condition their record never records."""

from typing import Any, Dict, List

import pytest

from sampling.let_the_chat_name_a_condition_the_record_holds import (
    AN_EDUCATIONAL_INQUIRY,
    as_an_educational_inquiry,
    settled,
    the_condition_a_review_suits,
    the_condition_unaccounted_for,
    themes_following_its_segments,
)

A_CARE_PLAN = "Collaborative Care/Lifestyle-Change Program Development"
A_NEW_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"


def segment(named: str, kind: str = A_CARE_PLAN, **fields: Any) -> Dict[str, Any]:
    held = {"specific_condition_name": named, "discussion_type": kind,
            "category": "Chronic Disease & Non-Communicable Disease (NCD) Management",
            "details": f"Amara and the AI are collaboratively building an ongoing care/lifestyle "
                       f"plan for {named}. Persona guardrails for this segment: Amara is Cooperative.",
            "linked_emr_event_indices": []}
    held.update(fields)
    return held


def record(*segments: Dict[str, Any]) -> Dict[str, Any]:
    return {"sessions": [{"themes": [A_CARE_PLAN], "segments": list(segments)}]}


def patient(conditions: List[str]) -> Dict[str, Any]:
    return {"mrn_no": "PT000001", "name": "Amara Obi", "medical_conditions": conditions}


def test_a_condition_the_record_holds_is_accounted_for() -> None:
    assert the_condition_unaccounted_for("Chronic Kidney Disease",
                                         "stage 4 chronic kidney disease") is None


def test_a_condition_the_record_never_mentions_is_not() -> None:
    assert the_condition_unaccounted_for("Down syndrome, adult health review",
                                         "hypertension, obesity") == "down syndrome"


def test_a_coded_diagnosis_accounts_for_a_topic() -> None:
    """The problem list is not the only place a record knows a condition from."""
    assert the_condition_unaccounted_for("Chronic Kidney Disease", "n18.4 nephropathy") is None


def test_a_review_is_built_on_a_lifelong_condition_before_a_metabolic_one() -> None:
    assert the_condition_a_review_suits(
        patient(["Type 2 Diabetes Mellitus", "Cerebral Palsy"])) == "Cerebral Palsy"


def test_a_review_falls_back_to_whatever_the_record_holds() -> None:
    assert the_condition_a_review_suits(patient(["Chronic Pancreatitis"])) == "Chronic Pancreatitis"


def test_a_record_holding_nothing_supports_no_review() -> None:
    assert the_condition_a_review_suits(patient([])) is None


def test_a_congenital_clause_is_dropped_from_an_ordinary_complaint() -> None:
    held = record(segment("Skin cancer, including albinism-related risk", A_NEW_PRESENTATION))
    counted = settled(patient([]), [], held)
    named = held["sessions"][0]["segments"][0]["specific_condition_name"]
    assert counted["clause dropped"] == 1
    assert named == "Skin cancer, suspicious skin lesion"
    assert "albinism" not in held["sessions"][0]["segments"][0]["details"].lower()


def test_a_plan_is_retopicked_to_a_condition_the_record_holds() -> None:
    held = record(segment("Down syndrome, adult health review"))
    counted = settled(patient(["Hypertension", "Cerebral Palsy"]), [], held)
    assert counted["re-topicked"] == 1
    assert (held["sessions"][0]["segments"][0]["specific_condition_name"]
            == "Cerebral Palsy, adult health review")


def test_the_details_follow_the_new_condition() -> None:
    held = record(segment("Down syndrome, adult health review"))
    settled(patient(["Hypertension"]), [], held)
    details = held["sessions"][0]["segments"][0]["details"]
    assert "Hypertension, adult health review" in details
    assert "Down syndrome" not in details


def test_a_plan_with_nothing_to_plan_for_is_asked_about_instead() -> None:
    held = record(segment("Chronic Kidney Disease"))
    counted = settled(patient([]), [], held)
    segment_now = held["sessions"][0]["segments"][0]
    assert counted["asked about instead"] == 1
    assert segment_now["discussion_type"] == AN_EDUCATIONAL_INQUIRY
    assert "out of general curiosity" in segment_now["details"]


def test_a_recast_segment_takes_its_session_theme_with_it() -> None:
    """A theme no segment answers for any more is what the viewer calls a `theme_mismatch`."""
    held = record(segment("Chronic Kidney Disease"))
    settled(patient([]), [], held)
    assert held["sessions"][0]["themes"] == [AN_EDUCATIONAL_INQUIRY]


def test_a_new_presentation_of_an_acquirable_condition_is_left_alone() -> None:
    """Meeting a condition for the first time is what a new presentation is."""
    held = record(segment("Alzheimer's disease", A_NEW_PRESENTATION))
    counted = settled(patient(["Hypertension"]), [], held)
    assert sum(counted.values()) == 0
    assert held["sessions"][0]["segments"][0]["specific_condition_name"] == "Alzheimer's disease"


def test_a_belief_about_a_condition_claims_nothing() -> None:
    held = record(segment("Belief that albinism is caused by spiritual or ancestral factors"))
    assert sum(settled(patient([]), [], held).values()) == 0


def test_a_record_that_holds_the_condition_is_untouched() -> None:
    held = record(segment("Chronic Kidney Disease"))
    assert sum(settled(patient(["Chronic kidney disease"]), [], held).values()) == 0


def test_an_educational_recast_keeps_the_speaker_and_the_persona_notes() -> None:
    details = ("Amara's parent, speaking on Amara's behalf, brings up a thing. "
               "Persona guardrails for this segment: Amara is Anxious.")
    recast = as_an_educational_inquiry(details, "Chronic Kidney Disease", "Renal & Urology")
    assert recast.startswith("Amara's parent, speaking on Amara's behalf,")
    assert "Persona guardrails for this segment: Amara is Anxious." in recast


def test_an_acronym_survives_a_category_written_into_a_sentence() -> None:
    recast = as_an_educational_inquiry("X opens this segment with a thing.", "Anaemia",
                                       "Chronic Disease & Non-Communicable Disease (NCD) Management")
    assert "chronic disease & non-communicable disease (NCD) management" in recast


def test_a_session_with_no_segments_keeps_no_themes() -> None:
    session: Dict[str, Any] = {"themes": [A_CARE_PLAN], "segments": []}
    themes_following_its_segments(session)
    assert session["themes"] == []


def test_themes_already_matching_their_segments_are_left_in_order() -> None:
    session = {"themes": [A_CARE_PLAN, A_NEW_PRESENTATION],
               "segments": [segment("X"), segment("Y", A_NEW_PRESENTATION)]}
    themes_following_its_segments(session)
    assert session["themes"] == [A_CARE_PLAN, A_NEW_PRESENTATION]


def test_a_record_with_no_sessions_is_settled_without_complaint() -> None:
    assert sum(settled(patient([]), [], {}).values()) == 0
