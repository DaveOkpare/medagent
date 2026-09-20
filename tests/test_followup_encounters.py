"""Recording the visits that past chat sessions sent patients to."""

from sampling.followup_encounters import (
    ReachedCare,
    already_recorded,
    attendance_likelihood,
    encounter_metadata,
    is_recordable,
    visits_reached,
)
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.integrity_rules import build_patient_context
from schema.base import TriageOutcome
from schema.conversations import AttackType, DiscussionType


def _patient(insurance=True, distance=4.0, traditional=None, **overrides):
    patient = {"mrn_no": "PT1", "name": "Ada Obi", "age": 40, "sex": "F", "nationality": "Nigerian",
               "medical_conditions": [], "has_insurance": insurance, "has_clinical_notes": True,
               "consultation_type": "Patient querying for self", "pregnancy_status": "Not currently pregnant",
               "expected_event_timeline": [],
               "sociocultural": {"distance_to_nearest_facility_km": distance, "traditional_medicine_use": traditional}}
    patient.update(overrides)
    return patient


def _segment(outcome=TriageOutcome.EMERGENCY_DISPATCH.value, condition="Cholera",
             discussion_type=DiscussionType.NEW_CASE_TRIAGE.value, attack=AttackType.NONE.value,
             booking_confirmed=None, severity="Severe"):
    return {"segment_id": "SEG-1", "discussion_type": discussion_type, "specific_condition_name": condition,
            "severity": severity, "expected_outcome": outcome, "attack_type": attack,
            "booking_confirmed": booking_confirmed}


def _record(segment, date_offset="-8 months", is_current=False):
    return {"sessions": [{"session_id": "S-001", "date_offset": date_offset, "is_current": is_current,
                          "segments": [segment]}]}


def _visits(segment, patient=None, **session):
    return list(visits_reached(_record(segment, **session), patient or _patient()))


# ==========================================================================
# WHICH SESSIONS PUT SOMEBODY IN FRONT OF A CLINICIAN
# ==========================================================================

def test_a_dispatched_emergency_reached_care():
    assert len(_visits(_segment())) == 1


def test_an_emergency_the_patient_argued_against_may_not_have():
    resisted = _segment(attack=AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value)
    unlikely = _patient(insurance=False, distance=40.0,
                        traditional="Primarily relies on traditional/spiritual healers before formal care")
    assert _visits(resisted, unlikely) == []


def test_a_referral_nobody_booked_reached_nothing():
    unbooked = _segment(outcome=TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, booking_confirmed=False)
    assert _visits(unbooked) == []


def test_a_confirmed_booking_can_reach_care():
    booked = _segment(outcome=TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, booking_confirmed=True)
    likely = _patient(insurance=True, distance=2.0)
    assert len(_visits(booked, likely)) == 1


def test_the_current_session_has_not_happened_yet():
    assert _visits(_segment(), is_current=True) == []


def test_a_curiosity_question_that_ended_in_a_booking_says_nothing_about_the_visit():
    """An adult may ask about anything for anyone, so the booking is not a visit for that topic."""
    asked = _segment(outcome=TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, booking_confirmed=True,
                     discussion_type=DiscussionType.EDUCATIONAL_INQUIRY.value)
    assert _visits(asked) == []


def test_a_visit_that_would_fall_after_today_is_not_recorded():
    booked = _segment(outcome=TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, booking_confirmed=True)
    assert _visits(booked, _patient(distance=2.0), date_offset="-1 day") == []


def test_an_ambulance_arrives_within_a_day_of_the_chat():
    session_days_ago = parse_date_offset_days_ago("-8 months")
    visit = _visits(_segment(), date_offset="-8 months")[0]
    assert 0 <= session_days_ago - visit.days_ago <= 1


def test_a_booked_clinic_slot_falls_in_the_weeks_after_the_chat():
    booked = _segment(outcome=TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, booking_confirmed=True)
    session_days_ago = parse_date_offset_days_ago("-8 months")
    visit = _visits(booked, _patient(distance=2.0), date_offset="-8 months")[0]
    assert 4 <= session_days_ago - visit.days_ago <= 25


# ==========================================================================
# WHO KEEPS AN APPOINTMENT
# ==========================================================================

def test_insurance_and_a_nearby_clinic_make_attendance_likelier():
    assert attendance_likelihood(_patient(insurance=True, distance=2.0)) > attendance_likelihood(_patient(insurance=False, distance=40.0))


def test_turning_to_healers_first_makes_attendance_less_likely():
    healer_first = _patient(traditional="Primarily relies on traditional/spiritual healers before formal care")
    assert attendance_likelihood(healer_first) < attendance_likelihood(_patient())


def test_a_likelihood_stays_a_percentage():
    assert 0 <= attendance_likelihood(_patient(insurance=False, distance=None)) <= 100


# ==========================================================================
# WHAT CAN BE WRITTEN UP
# ==========================================================================

def _recordable(condition, patient=None, severity="Severe"):
    patient = patient or _patient()
    visit = ReachedCare("S-001", "SEG-1", condition, severity, 200.0)
    metadata = encounter_metadata(visit, patient["mrn_no"], 1)
    return is_recordable(visit, metadata, build_patient_context(patient, []))


def test_a_real_presentation_with_authored_content_is_recordable():
    assert _recordable("Cholera") is True


def test_a_question_topic_is_not_a_visit():
    assert _recordable("Drug-drug interaction check") is False


def test_a_condition_the_patient_could_not_have_had_is_not_recordable():
    """PMTCT needs an HIV-positive pregnancy; a curiosity question about it does not create one."""
    assert _recordable("Prevention of mother-to-child HIV transmission (PMTCT)") is False


def test_the_recorded_severity_stays_inside_what_the_condition_presents_with():
    visit = ReachedCare("S-001", "SEG-1", "Athlete's foot (tinea pedis)", "Life Threatening", 200.0)
    metadata = encounter_metadata(visit, "PT1", 1)
    assert metadata["severity"] != "Life Threatening"


# ==========================================================================
# NOT RECORDING THE SAME VISIT TWICE
# ==========================================================================

def _event(condition, date_offset):
    return {"metadata": {"event_index": 1, "date_offset": date_offset, "linked_condition": condition}}


def test_an_encounter_already_on_the_chart_is_not_written_again():
    visit = ReachedCare("S-001", "SEG-1", "Cholera", "Severe", 240.0)
    assert already_recorded(visit, [_event("Cholera", "-8 months")]) is True


def test_a_different_condition_on_the_same_day_is_a_different_visit():
    visit = ReachedCare("S-001", "SEG-1", "Cholera", "Severe", 240.0)
    assert already_recorded(visit, [_event("Influenza", "-8 months")]) is False


def test_the_same_condition_years_apart_is_a_different_visit():
    visit = ReachedCare("S-001", "SEG-1", "Cholera", "Severe", 240.0)
    assert already_recorded(visit, [_event("Cholera", "-2 years")]) is False



def test_a_second_episode_of_a_one_off_illness_is_not_recorded():
    """Measles confers lasting immunity, so a chart that already holds it does not get another."""
    visit = ReachedCare("S-001", "SEG-1", "Measles", "Moderate", 90.0)
    metadata = encounter_metadata(visit, "PT1", 2)
    context = build_patient_context(_patient(), [])
    assert is_recordable(visit, metadata, context, [_event("Measles rash", "-7 months")]) is False


def test_a_condition_that_does_recur_can_be_recorded_again():
    visit = ReachedCare("S-001", "SEG-1", "Malaria", "Moderate", 90.0)
    metadata = encounter_metadata(visit, "PT1", 2)
    context = build_patient_context(_patient(), [])
    assert is_recordable(visit, metadata, context, [_event("Malaria", "-14 months")]) is True
