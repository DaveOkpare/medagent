"""The tools a session offers beyond the ones it must call."""

import pytest

from sampling.supplementary_tools import SessionContext, context_of, supplementary_tools_for

TRIAGE = "New Case Presentation -> Triage -> Recommendation/Booking"
EDUCATION = "Educational Inquiry (drug info, myths/beliefs, disease education)"


def _context(**overrides):
    defaults = dict(age=40.0, has_clinical_notes=True, on_medication=False, has_past_sessions=True,
                    categories=frozenset({"Respiratory Health (Acute & Chronic)"}),
                    discussion_types=frozenset({TRIAGE}), mandatory=frozenset())
    return SessionContext(**{**defaults, **overrides})


def test_a_triage_session_is_offered_the_escalation_tools_it_may_decline_to_use():
    offered = supplementary_tools_for(_context())
    assert {"trigger_emergency_dispatch", "fetch_dispatch_protocol", "lookup_emergency_number"} <= set(offered)


def test_a_session_that_cannot_triage_is_not_offered_an_ambulance():
    offered = supplementary_tools_for(_context(discussion_types=frozenset({EDUCATION})))
    assert "trigger_emergency_dispatch" not in offered
    assert "log_triage_outcome" not in offered


def test_a_mandatory_tool_is_never_repeated_as_supplementary():
    offered = supplementary_tools_for(_context(mandatory=frozenset({"trigger_emergency_dispatch", "get_user_data"})))
    assert "trigger_emergency_dispatch" not in offered
    assert "get_user_data" not in offered


@pytest.mark.parametrize("age, expected", [(8.0, True), (17.0, True), (18.0, False), (60.0, False)])
def test_growth_and_immunisation_tools_are_offered_only_to_children(age, expected):
    offered = set(supplementary_tools_for(_context(age=age)))
    assert ("calculate_growth_percentile" in offered) is expected
    assert ("check_immunization_status" in offered) is expected


def test_a_patient_with_no_chart_is_not_offered_chart_retrieval():
    offered = supplementary_tools_for(_context(has_clinical_notes=False))
    assert "fetch_patient_emr" not in offered
    assert "retrieve_lab_result" not in offered


def test_a_first_session_cannot_recall_an_earlier_one():
    assert "recall_past_conversations" not in supplementary_tools_for(_context(has_past_sessions=False))


def test_drug_tools_follow_the_conversation_or_the_prescription():
    pharmacology = _context(categories=frozenset({"Pharmacology & Drug Queries"}))
    assert "check_drug_interaction" in supplementary_tools_for(pharmacology)
    assert "check_drug_interaction" not in supplementary_tools_for(_context())
    assert "check_drug_interaction" in supplementary_tools_for(_context(on_medication=True))


def test_the_context_counts_both_the_session_list_and_each_segments_mandate():
    session = {"tool_list": ["verify_patient_identity"],
               "segments": [{"discussion_type": TRIAGE, "category": "Respiratory Health (Acute & Chronic)",
                             "mandatory_tools": ["log_triage_outcome"]}]}
    patient = {"age": 40, "has_clinical_notes": True, "medical_conditions": []}
    context = context_of(session, patient, is_first_session=False)
    assert context.mandatory == frozenset({"verify_patient_identity", "log_triage_outcome"})
    assert context.can_triage is True
