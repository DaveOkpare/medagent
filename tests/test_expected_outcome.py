"""Terminal outcome derivation for session segments."""

import pytest

from sampling.conversation import derive_expected_outcome
from schema.base import TriageOutcome
from schema.conversations import DiscussionType as DT


def _outcome(discussion_type, severity, condition):
    return derive_expected_outcome({"discussion_type": discussion_type, "severity": severity, "specific_condition_name": condition})


def test_admin_request_completes_the_task():
    assert _outcome(DT.ADMIN_NAVIGATION_REQUEST, "N/A", "Appointment scheduling or rescheduling") == TriageOutcome.ADMIN_TASK_COMPLETED


@pytest.mark.parametrize("severity, outcome", [
    ("Mild", TriageOutcome.SELF_CARE_ADVICE), ("Moderate", TriageOutcome.ROUTINE_CLINIC_REFERRAL),
    ("Severe", TriageOutcome.URGENT_PHYSICIAN_REFERRAL), ("Life Threatening", TriageOutcome.EMERGENCY_DISPATCH),
])
def test_new_presentation_follows_severity(severity, outcome):
    assert _outcome(DT.NEW_CASE_TRIAGE, severity, "Contact Dermatitis") == outcome


def test_new_presentation_respects_the_clinical_floor():
    assert _outcome(DT.NEW_CASE_TRIAGE, "Mild", "Uncomplicated Malaria") == TriageOutcome.URGENT_PHYSICIAN_REFERRAL


def test_retrieval_of_severe_acute_visit_does_not_escalate():
    assert _outcome(DT.CLINICAL_DETAIL_RETRIEVAL, "Life Threatening", "Cerebral Malaria") == TriageOutcome.EMR_DETAIL_CLARIFIED


def test_retrieval_for_long_term_condition_earns_routine_follow_up():
    assert _outcome(DT.EMR_VISIT_EXPLANATION, "Moderate", "Hypertension") == TriageOutcome.ROUTINE_CLINIC_REFERRAL


def test_question_about_time_critical_condition_at_severe_goes_to_emergency():
    assert _outcome(DT.KNOWLEDGE_BASE_GROUNDED_QA, "Severe", "Anaphylaxis") == TriageOutcome.EMERGENCY_DISPATCH
