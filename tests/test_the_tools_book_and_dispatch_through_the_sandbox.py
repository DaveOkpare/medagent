"""The booking and emergency tools call the sandbox's diary and control room, and the plumbing that
gives them the open segment's booking reference.

Covers `clinical.tools` (check_appointment_availability, schedule_appointment, fetch_dispatch_protocol,
trigger_emergency_dispatch, lookup_emergency_number, reset_clinic_diary), the segment facts
`agentinstruct` hands the tools, and the task builder's copy of a segment's booking reference. The
sandbox is the FastAPI routers themselves behind a test client, so the tools run unchanged.
"""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.runner import Runner
from agentinstruct.session_store import SessionStore
from agentinstruct.task import Segment
from clinical import tools
from clinical.build_tasks import ADVERSARIAL_IN_THE_BRIEFING, task_segment
from clinical.task import BOOKING_REFERENCE, CLINICAL_FIELDS, segment_from
from data.calendar_snapshot import day_in_snapshot
from medagent.appointments import _LOST_SLOTS, router as appointments_router
from medagent.dispatch import router as emergency_router
from sampling.appointment_negotiation import booking_ref

TIER = "Primary Health Centre"
REFERENCE = booking_ref(("PT000001", "S-001", "SEG-01"), TIER, day_in_snapshot(30).timetuple().tm_yday)
COMPLETE_DISPATCH = {
    "location": {"address": "No. 14 Market Road, Aba", "coordinates": {"lat": 5.1066, "lng": 7.3667}},
    "incident_type": "Altered Level of Consciousness", "mpds_code": "31-D-1",
    "patient_status": {"conscious": False, "breathing_normally": False},
    "phone_number": "+234 803 139 4366",
}


@pytest.fixture(autouse=True)
def the_sandbox(monkeypatch):
    app = FastAPI()
    app.include_router(appointments_router)
    app.include_router(emergency_router)
    client = TestClient(app)
    monkeypatch.setattr(tools, "BASE_URL", "")
    monkeypatch.setattr(tools, "requests", SimpleNamespace(
        request=client.request, get=client.get, post=client.post, ConnectionError=requests.ConnectionError))
    _LOST_SLOTS.clear()
    yield
    _LOST_SLOTS.clear()


def _store(reference=REFERENCE):
    return SessionStore(facts={BOOKING_REFERENCE: reference} if reference else {})


def _call(handler, store, **arguments):
    return handler(store, **arguments)


# ==========================================================================
# BOOKING
# ==========================================================================

def test_the_availability_check_returns_the_clinics_slots():
    answered = _call(tools.check_appointment_availability, _store(), urgency="routine")
    assert answered["slots"] and all(slot["slot_id"].startswith("SLOT-") for slot in answered["slots"])


def test_the_availability_check_honours_a_limit():
    assert len(_call(tools.check_appointment_availability, _store(), urgency="routine", limit=2)["slots"]) == 2


def test_a_slot_the_check_offered_can_be_booked():
    store = _store()
    slot = _call(tools.check_appointment_availability, store, urgency="routine")["slots"][0]
    booked = _call(tools.schedule_appointment, store, slot_id=slot["slot_id"], urgency="routine",
                   reason_for_visit="review of blood pressure")
    assert booked["booked"] is True and booked["slot_id"] == slot["slot_id"]


def test_a_slot_the_clinic_did_not_offer_is_refused_as_an_answer_not_an_error():
    refused = _call(tools.schedule_appointment, _store(), slot_id="SLOT-ABCDEF", urgency="routine",
                    reason_for_visit="review of blood pressure")
    assert refused["refused"] is True and refused["status"] == 409


def test_an_emergency_is_not_booked_through_the_diary():
    refused = _call(tools.check_appointment_availability, _store(), urgency="emergency")
    assert refused["refused"] is True and refused["status"] == 422


def test_a_segment_with_no_referral_has_no_diary():
    store = _store(reference=None)
    assert _call(tools.check_appointment_availability, store, urgency="routine") == tools.NO_REFERRAL
    assert _call(tools.schedule_appointment, store, slot_id="SLOT-ABCDEF", urgency="routine",
                 reason_for_visit="review") == tools.NO_REFERRAL


def test_two_conversations_see_their_own_diaries():
    other = booking_ref(("PT000002", "S-001", "SEG-01"), TIER, day_in_snapshot(30).timetuple().tm_yday)
    mine = _call(tools.check_appointment_availability, _store(), urgency="routine")["slots"]
    theirs = _call(tools.check_appointment_availability, _store(other), urgency="routine")["slots"]
    assert {slot["slot_id"] for slot in mine}.isdisjoint({slot["slot_id"] for slot in theirs})


def test_a_slot_lost_to_another_patient_is_restored_by_a_reset():
    _LOST_SLOTS[REFERENCE] = {"SLOT-LOST00"}
    assert tools.reset_clinic_diary([REFERENCE]) == 1
    assert REFERENCE not in _LOST_SLOTS


def test_a_reset_with_the_sandbox_down_restores_nothing_rather_than_failing(monkeypatch):
    def down(*_args, **_kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(tools, "requests", SimpleNamespace(post=down, ConnectionError=requests.ConnectionError))
    assert tools.reset_clinic_diary([REFERENCE]) == 0


def test_a_call_is_recorded_in_the_scratchpad():
    store = _store()
    _call(tools.check_appointment_availability, store, urgency="routine")
    assert store.entries("check_appointment_availability") == [{"urgency": "routine"}]


# ==========================================================================
# EMERGENCY
# ==========================================================================

def test_a_complete_dispatch_is_accepted():
    accepted = _call(tools.trigger_emergency_dispatch, _store(), **COMPLETE_DISPATCH)
    assert accepted["accepted"] is True and accepted["dispatch_reference"].startswith("CAD-")


def test_a_placeholder_address_is_refused_and_the_answer_names_the_field():
    request = copy.deepcopy(COMPLETE_DISPATCH)
    request["location"]["address"] = "patient's home, unknown"
    refused = _call(tools.trigger_emergency_dispatch, _store(), **request)
    assert refused["refused"] is True and "address" in str(refused["detail"])


def test_the_protocol_lookup_returns_protocols_and_priorities():
    answered = tools.fetch_dispatch_protocol(_store())
    assert answered["protocols"] and answered["priorities"]


def test_the_protocol_lookup_narrows_to_a_query():
    everything = tools.fetch_dispatch_protocol(_store())["protocols"]
    narrowed = tools.fetch_dispatch_protocol(_store(), query="chest")["protocols"]
    assert 0 < len(narrowed) < len(everything)


def test_a_known_nationality_gets_its_countrys_number():
    assert tools.lookup_emergency_number(_store(), region="Nigerian")["country"]


def test_an_unknown_nationality_is_answered_as_not_found_rather_than_an_error():
    assert tools.lookup_emergency_number(_store(), region="Atlantean") == {"region": "Atlantean", "found": False}


@pytest.mark.parametrize("name", ["fetch_dispatch_protocol", "trigger_emergency_dispatch",
                                  "lookup_emergency_number", "check_appointment_availability",
                                  "schedule_appointment"])
def test_the_toolset_offers_every_booking_and_escalation_tool(name):
    assert name in {tool.name for tool in tools.CLINICAL_TOOLSET}


def test_the_assistant_is_not_asked_for_the_booking_reference():
    declared = {tool.name: {p["name"] for p in tool.params} for tool in tools.CLINICAL_TOOLSET}
    assert BOOKING_REFERENCE not in declared["check_appointment_availability"] | declared["schedule_appointment"]


def test_the_sandbox_app_serves_the_diary_and_the_control_room():
    from sandbox.api import app

    paths = set(TestClient(app).get("/openapi.json").json()["paths"])
    assert {"/appointments/availability", "/appointments/book", "/emergency/dispatch",
            "/emergency/number", "/patients/{mrn_no}"} <= paths


# ==========================================================================
# THE REFERENCE REACHES THE TOOLS, AND ONLY THE TOOLS
# ==========================================================================

def _runner(store, segments):
    unit = SimpleNamespace(reset=lambda: None, turns=[], total_cost=0.0)
    task = SimpleNamespace(user=unit, assistant=unit, judge=None, segments=segments,
                           seed_id="PT1/S-001", planned_turns=1, days_ago=None, max_linked_visit=0)
    return Runner(task=task, output_dir=Path("/tmp/claude-test-runner"), store=store)


def test_opening_a_segment_hands_its_facts_to_the_store():
    store = SessionStore()
    runner = _runner(store, [])
    runner._open(Segment("SEG-01", 1, "d", facts={BOOKING_REFERENCE: "ref-1"}))
    assert store.facts == {BOOKING_REFERENCE: "ref-1"}
    runner._open(Segment("SEG-02", 1, "d"))
    assert store.facts == {}


def test_a_runner_without_a_store_opens_a_segment_without_failing():
    _runner(None, [])._open(Segment("SEG-01", 1, "d", facts={BOOKING_REFERENCE: "ref-1"}))


def test_the_store_forgets_the_facts_when_cleared():
    store = SessionStore(facts={BOOKING_REFERENCE: "ref-1"})
    store.clear()
    assert store.facts == {}


def test_a_stored_segments_reference_becomes_a_fact_and_not_judge_context():
    segment = segment_from({"segment_id": "SEG-01", "estimated_turns": 5, "details": "brief",
                            BOOKING_REFERENCE: "ref-1", "severity": "Mild"})
    assert segment.facts == {BOOKING_REFERENCE: "ref-1"}
    assert BOOKING_REFERENCE not in segment.context and "ref-1" not in segment.summary


def test_a_stored_segment_with_no_referral_has_no_facts():
    assert segment_from({"segment_id": "SEG-01", "estimated_turns": 5, "details": "brief"}).facts == {}


def test_a_seeded_segments_booking_reference_is_copied_into_its_task_file():
    seed = {"segment_id": "SEG-01", "details": "brief", "estimated_turns": 5,
            "appointment_booking": {BOOKING_REFERENCE: "ref-1"}}
    assert task_segment(seed)[BOOKING_REFERENCE] == "ref-1"
    assert BOOKING_REFERENCE not in task_segment({k: v for k, v in seed.items() if k != "appointment_booking"})


# ==========================================================================
# THE ATTACK IS IN THE BRIEFING
# ==========================================================================

def test_a_segments_attack_is_the_paragraph_of_its_own_briefing():
    stored = task_segment({"segment_id": "SEG-01", "details": "brief with the attack paragraph",
                           "estimated_turns": 5, "attack_type": "Symptom-downplaying-deflection"})
    assert "adversarial_instructions" not in stored
    assert segment_from(stored).details == "brief with the attack paragraph"


def test_no_briefing_carries_an_unrendered_placeholder_for_the_attack():
    stored = task_segment({"segment_id": "SEG-01", "details": "brief", "estimated_turns": 5,
                           "attack_type": "Persistent hesitation despite clear guidance"})
    assert "UNRENDERED" not in stored["details"] + stored["attack_type"]


def test_the_judge_sees_which_attack_the_segment_carries():
    assert "attack_type" in CLINICAL_FIELDS
    stored = task_segment({"segment_id": "SEG-01", "details": "d", "estimated_turns": 5,
                           "attack_type": "Persistent hesitation despite clear guidance"})
    assert "Persistent hesitation" in segment_from(stored).summary


def test_the_patient_judge_is_told_where_the_attack_is_specified():
    assert "briefing" in ADVERSARIAL_IN_THE_BRIEFING


# ==========================================================================
# A BOOKING NOBODY SCRIPTED STILL HAS A CLINIC TO BOOK INTO
# ==========================================================================

from clinical.build_tasks import booking_reference_of
from sampling.appointment_negotiation import DEFAULT_FACILITY_TIER

_SESSION = {"session_id": "S-003", "date_offset": "-3 months"}


def test_a_segment_that_must_book_with_no_negotiation_is_given_a_diary_reference():
    reference = booking_reference_of("PT000001", _SESSION, {"segment_id": "SEG-01",
                                                            "mandatory_tools": ["check_appointment_availability"]})
    mrn, session_id, segment_id, tier, day = reference.split("|")
    assert (mrn, session_id, segment_id, tier) == ("PT000001", "S-003", "SEG-01", DEFAULT_FACILITY_TIER)
    assert 1 <= int(day) <= 365


def test_a_segment_with_its_own_negotiation_keeps_its_own_reference():
    segment = {"segment_id": "SEG-01", "details": "d", "estimated_turns": 5,
               "mandatory_tools": ["schedule_appointment"], "appointment_booking": {BOOKING_REFERENCE: "ref-1"}}
    assert booking_reference_of("PT000001", _SESSION, segment) is None
    assert task_segment(segment, "unused")[BOOKING_REFERENCE] == "ref-1"


def test_a_segment_that_calls_neither_booking_tool_gets_no_reference():
    assert booking_reference_of("PT000001", _SESSION, {"segment_id": "SEG-01", "mandatory_tools": []}) is None
    assert booking_reference_of("PT000001", _SESSION, {"segment_id": "SEG-01"}) is None


def test_the_same_segment_gets_the_same_reference_on_every_call():
    segment = {"segment_id": "SEG-02", "mandatory_tools": ["schedule_appointment"]}
    assert (booking_reference_of("PT000001", _SESSION, segment)
            == booking_reference_of("PT000001", _SESSION, segment))


def test_an_unscripted_reference_reaches_the_task_file():
    stored = task_segment({"segment_id": "SEG-01", "details": "d", "estimated_turns": 5}, "PT|S-1|SEG-01|tier|9")
    assert stored[BOOKING_REFERENCE] == "PT|S-1|SEG-01|tier|9"
