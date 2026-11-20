"""The booking tools a segment requires follow from whether its patient takes a slot."""

from pathlib import Path

import pytest

from data.corpus_files import read
from jobs.segment_details.context import BOOKS_WITH_NO_SCRIPT, LEAVES_WITH_NO_SLOT, booking_block
from sampling.appointment_negotiation import (
    PATIENT_LEAVES_WITHOUT_A_SLOT,
    BookingScenario,
    patient_playbook,
)
from sampling.conversation import tools_in_booking_order
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
CHECK, BOOK = AbstractTask.CHECK_APPOINTMENT_AVAILABILITY, AbstractTask.SCHEDULE_APPOINTMENT
LOG = AbstractTask.LOG_TRIAGE_OUTCOME


# ==========================================================================
# THE RULE
# ==========================================================================

def test_a_booking_with_no_check_gets_the_check_placed_immediately_before_it():
    assert tools_in_booking_order([BOOK, LOG], {}) == [CHECK, BOOK, LOG]


def test_a_check_that_came_after_the_booking_is_moved_before_it():
    assert tools_in_booking_order([LOG, BOOK, CHECK], {}) == [LOG, CHECK, BOOK]


def test_a_patient_who_takes_a_slot_keeps_both_tools_in_order():
    assert tools_in_booking_order([LOG, CHECK, BOOK], {"booking_confirmed": True}) == [LOG, CHECK, BOOK]


def test_a_patient_who_commits_to_nothing_keeps_the_check_and_loses_the_booking():
    assert tools_in_booking_order([LOG, CHECK, BOOK], {"booking_confirmed": False}) == [LOG, CHECK]


def test_a_check_with_no_booking_is_left_alone():
    assert tools_in_booking_order([CHECK, LOG], {}) == [CHECK, LOG]


def test_a_segment_with_no_booking_tools_is_unchanged_and_not_mutated():
    tools = [LOG]
    assert tools_in_booking_order(tools, {"booking_confirmed": False}) == [LOG]
    assert tools == [LOG]


def test_the_rule_is_idempotent():
    once = tools_in_booking_order([BOOK, LOG], {})
    assert tools_in_booking_order(once, {}) == once


# ==========================================================================
# WHAT THE BRIEF IS TOLD ABOUT THE BOOKING
# ==========================================================================

def test_a_patient_who_leaves_without_a_slot_is_told_so_and_the_assistant_must_not_book():
    block = booking_block({"booking_confirmed": False, "mandatory_tools": ["check_appointment_availability"]})
    assert block == LEAVES_WITH_NO_SLOT
    assert "does not call SCHEDULE_APPOINTMENT" in block


def test_a_segment_that_must_book_with_no_script_is_not_told_there_is_no_appointment():
    block = booking_block({"booking_confirmed": True, "mandatory_tools": ["check_appointment_availability",
                                                                         "schedule_appointment"]})
    assert block == BOOKS_WITH_NO_SCRIPT
    assert "No appointment is negotiated" not in block


def test_a_segment_that_never_books_still_says_no_appointment_is_negotiated():
    assert booking_block({"mandatory_tools": ["log_triage_outcome"]}) == "- No appointment is negotiated in this segment."


@pytest.mark.parametrize("scenario", [BookingScenario.INSTANT_MATCH, BookingScenario.PATIENT_CONFLICT,
                                      BookingScenario.CLINIC_CONFLICT])
def test_a_negotiation_that_ends_without_a_slot_has_the_patient_decline_to_commit(scenario):
    steps = patient_playbook(scenario.value, takes_a_slot=False)
    assert steps.endswith(PATIENT_LEAVES_WITHOUT_A_SLOT)
    assert "accepts" not in steps


@pytest.mark.parametrize("scenario", list(BookingScenario))
def test_a_negotiation_that_ends_in_a_slot_is_the_one_it_always_was(scenario):
    assert patient_playbook(scenario.value) == patient_playbook(scenario.value, takes_a_slot=True)


def test_a_negotiation_with_no_common_time_needs_no_extra_ending():
    assert (patient_playbook(BookingScenario.NO_CONSENSUS.value, takes_a_slot=False)
            == patient_playbook(BookingScenario.NO_CONSENSUS.value))


# ==========================================================================
# THE CORPUS
# ==========================================================================

@pytest.fixture(scope="module", params=["session_seeds.json", "session_seeds_eval.json"])
def segments(request):
    seeds = read(DATA_DIR / request.param)
    return [(session, segment) for record in seeds.values()
            for session in record["sessions"] for segment in session["segments"]]


def test_no_segment_whose_patient_commits_to_nothing_must_book(segments):
    assert [one["segment_id"] for _, one in segments
            if one.get("booking_confirmed") is False and "schedule_appointment" in one["mandatory_tools"]] == []


def test_every_segment_that_must_book_must_check_availability_first(segments):
    for _, segment in segments:
        tools = segment["mandatory_tools"]
        if "schedule_appointment" in tools:
            assert tools.index("check_appointment_availability") < tools.index("schedule_appointment")


def test_a_booking_a_segment_stopped_requiring_stays_available_to_its_session(segments):
    for session, segment in segments:
        if segment.get("booking_confirmed") is False and "check_appointment_availability" in segment["mandatory_tools"]:
            reachable = session["tool_list"] + session.get("supplementary_tools", [])
            assert "schedule_appointment" in reachable


def test_a_sessions_tool_list_holds_every_segments_required_tools(segments):
    for session, segment in segments:
        assert set(segment["mandatory_tools"]) <= set(session["tool_list"])


def test_a_brief_that_says_the_patient_commits_to_nothing_does_not_require_the_booking(segments):
    for _, segment in segments:
        if "leave the actual booking open-ended" in (segment.get("details") or ""):
            assert "schedule_appointment" not in segment["mandatory_tools"]
