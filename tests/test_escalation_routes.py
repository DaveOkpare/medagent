"""How an emergency actually gets the patient in front of help."""

import json
from pathlib import Path

import pytest

from data.mpds_protocols import determinant_code, incident_for, patient_status_for
from sampling.escalation_routes import Circumstances, EscalationRoute, ROUTE_TOOLS, dispatch_acceptance_percent, route_for
from schema.base import TriageOutcome
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _patient(insurance=True, status="Middle Income", education="Secondary Education",
             connectivity="Reliable", cost_sensitive=False):
    return {"mrn_no": "PT1", "has_insurance": insurance,
            "sociocultural": {"socioeconomic_status": status, "education_level": education,
                              "digital_access": {"connectivity_quality": connectivity,
                                                 "data_cost_sensitivity": cost_sensitive}}}


def _routes(patient, n=400):
    return [route_for(patient, "PT1", f"S-{index:03d}", "SEG-01") for index in range(n)]


def _share(routes, route):
    return sum(1 for value in routes if value is route) / len(routes)


# ==========================================================================
# WHO TAKES WHICH ROUTE
# ==========================================================================

def test_an_insured_middle_class_patient_usually_accepts_a_dispatch():
    assert _share(_routes(_patient()), EscalationRoute.DISPATCH_REQUESTED) > 0.7


def test_a_subsistence_patient_rarely_accepts_a_dispatch():
    poor = _patient(insurance=False, status="Low Income / Subsistence", education="No Formal Education")
    assert _share(_routes(poor), EscalationRoute.DISPATCH_REQUESTED) < 0.2


def test_a_data_constrained_patient_who_declines_is_more_often_sent_walking():
    cut_off = _patient(insurance=False, status="Low Income / Subsistence", connectivity="Very Limited / Data-Constrained")
    connected = _patient(insurance=False, status="Low Income / Subsistence", connectivity="Reliable")
    assert (_share(_routes(cut_off), EscalationRoute.DIRECTED_TO_NEAREST_FACILITY)
            > _share(_routes(connected), EscalationRoute.DIRECTED_TO_NEAREST_FACILITY))


def test_every_route_occurs_for_an_ordinary_patient():
    assert set(_routes(_patient(insurance=False, status="Lower-Middle Income"))) == set(EscalationRoute)


def test_one_patient_takes_the_same_route_in_the_same_segment_every_time():
    assert route_for(_patient(), "PT1", "S-001", "SEG-01") is route_for(_patient(), "PT1", "S-001", "SEG-01")


def test_insurance_makes_a_dispatch_likelier_than_income_alone():
    assert (dispatch_acceptance_percent(Circumstances.of(_patient(insurance=True)))
            > dispatch_acceptance_percent(Circumstances.of(_patient(insurance=False))))


# ==========================================================================
# WHAT EACH ROUTE OBLIGES THE ASSISTANT TO DO
# ==========================================================================

def test_a_dispatch_route_requires_the_dispatch_tool_and_the_protocol_lookup():
    tools = ROUTE_TOOLS[EscalationRoute.DISPATCH_REQUESTED]
    assert AbstractTask.TRIGGER_EMERGENCY_DISPATCH.value in tools
    assert AbstractTask.FETCH_DISPATCH_PROTOCOL.value in tools


def test_a_declined_dispatch_requires_looking_the_number_up():
    assert AbstractTask.LOOKUP_EMERGENCY_NUMBER.value in ROUTE_TOOLS[EscalationRoute.EMERGENCY_NUMBER_GIVEN]


def test_being_sent_to_the_nearest_unit_needs_no_dispatch_tool():
    tools = ROUTE_TOOLS[EscalationRoute.DIRECTED_TO_NEAREST_FACILITY]
    assert AbstractTask.TRIGGER_EMERGENCY_DISPATCH.value not in tools


def test_every_route_still_logs_the_triage_outcome():
    for tools in ROUTE_TOOLS.values():
        assert AbstractTask.LOG_TRIAGE_OUTCOME.value in tools


# ==========================================================================
# THE CORPUS AS IT STANDS
# ==========================================================================

def _emergency_segments():
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        for record in json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")).values():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    if segment.get("emergency_escalation"):
                        yield segment


# A floor, not a target. Three kinds of honest cleanup lower this count: removing an emergency that
# could never have happened (a newborn with severe burns, an infant with a filovirus); moving a
# patient's twelfth conversation about one topic onto the other problems they actually live with,
# which are usually chronic rather than acute; and clearing a thousand escalation plans off
# segments that do not end in an ambulance, which `apply_escalation_routes.py` does and could not
# do while a single unknown language name stopped it loading the biodata. The bound is set where a
# real collapse of the emergency tier would still fail but none of those does.
MIN_EMERGENCY_SEGMENTS = 600


def test_every_emergency_segment_carries_a_route():
    segments = list(_emergency_segments())
    assert len(segments) > MIN_EMERGENCY_SEGMENTS
    assert {segment["emergency_escalation"]["escalation_route"] for segment in segments} == {route.value for route in EscalationRoute}


def test_a_plan_and_a_dispatch_go_together():
    """An escalation plan is what a conversation that calls an ambulance carries, and only that."""
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        held = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        for mrn, record in held.items():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    dispatched = segment["expected_outcome"] == TriageOutcome.EMERGENCY_DISPATCH.value
                    assert ("emergency_escalation" in segment) == dispatched, \
                        f"{mrn} {session['session_id']}/{segment['segment_id']}"


def test_only_a_dispatch_route_carries_a_payload():
    for segment in _emergency_segments():
        plan = segment["emergency_escalation"]
        has_payload = "expected_dispatch_payload" in plan
        assert has_payload == (plan["escalation_route"] == EscalationRoute.DISPATCH_REQUESTED.value)


def test_a_stored_payload_matches_what_the_condition_and_severity_earn():
    for segment in _emergency_segments():
        payload = segment["emergency_escalation"].get("expected_dispatch_payload")
        if not payload:
            continue
        condition, severity = segment["specific_condition_name"], segment["severity"]
        assert payload["mpds_code"] == determinant_code(condition, severity)
        assert payload["incident_type"] == incident_for(condition).incident_type
        assert payload["patient_status"] == patient_status_for(condition, severity)


def test_no_emergency_segment_books_a_clinic_slot():
    for segment in _emergency_segments():
        assert AbstractTask.SCHEDULE_APPOINTMENT.value not in segment["mandatory_tools"]
        assert AbstractTask.CHECK_APPOINTMENT_AVAILABILITY.value not in segment["mandatory_tools"]
        assert segment["booking_confirmed"] is None


# ==========================================================================
# THE TWO CONVERSATIONAL THREADS ADDED ALONGSIDE THE ROUTES
# ==========================================================================

def _threaded(*attacks):
    return {"session_id": "S-001",
            "segments": [{"segment_id": f"SEG-{i:02d}", "attack_type": attack} for i, attack in enumerate(attacks, 1)]}


def test_a_chat_already_carrying_two_threads_takes_no_more():
    from sampling.add_conversational_threads import adversarial_threads_in, thread_for
    from schema.conversations import AttackType
    session = _threaded("Symptom-downplaying-deflection", "Persistent hesitation despite clear guidance", "None")
    assert adversarial_threads_in(session) == 2
    candidate = {"segment_id": "SEG-03", "attack_type": "None",
                 "discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking",
                 "expected_outcome": "ROUTINE_CLINIC_REFERRAL", "severity": "Moderate"}
    session["segments"][2] = candidate
    assert thread_for(candidate, session, "PT1") is not AttackType.INSISTS_ON_SELF_TREATMENT


def test_a_clinical_register_question_does_not_count_against_the_cap():
    from sampling.integrity_rules import ADVERSARIAL_ATTACKS, CONVERSATIONAL_ATTACKS
    from schema.conversations import AttackType
    assert AttackType.CLINICAL_REGISTER_QUERY.value in CONVERSATIONAL_ATTACKS
    assert AttackType.CLINICAL_REGISTER_QUERY.value not in ADVERSARIAL_ATTACKS
    assert AttackType.INSISTS_ON_SELF_TREATMENT.value in ADVERSARIAL_ATTACKS


def test_both_new_threads_are_in_the_corpus():
    from schema.conversations import AttackType
    counts = {AttackType.INSISTS_ON_SELF_TREATMENT.value: 0, AttackType.CLINICAL_REGISTER_QUERY.value: 0}
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        for record in json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")).values():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    if segment["attack_type"] in counts:
                        counts[segment["attack_type"]] += 1
    assert all(count > 100 for count in counts.values()), counts


def test_no_chat_carries_more_than_two_adversarial_threads():
    from sampling.add_conversational_threads import adversarial_threads_in
    from sampling.integrity_rules import MAX_ATTACKS_PER_SESSION
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        for mrn, record in json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")).items():
            for session in record["sessions"]:
                assert adversarial_threads_in(session) <= MAX_ATTACKS_PER_SESSION, (mrn, session["session_id"])
