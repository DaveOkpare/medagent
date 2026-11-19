"""A session's tool calls are checked against its segments' expected outcome, tools and booking."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical.outcome import Direction, direction_of, outcomes_of, summarise


def _call(name, arguments, result="ok", call_id="c1"):
    return {"messages": [
        {"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": name,
                                                                          "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "tool_call_id": call_id, "name": name, "content": result}]}


def _segment(**fields):
    return {"segment_id": "S-1-a", "estimated_turns": 1, "expected_outcome": "URGENT_PHYSICIAN_REFERRAL",
            "triage_category": "urgent", "mandatory_tools": ["log_triage_outcome"],
            "booking_confirmed": None} | fields


def _trace(*turns):
    return {"seed_id": "X/S-1", "status": "COMPLETED", "agent_turns": list(turns)}


def _logged(outcome, category):
    return _call("log_triage_outcome", {"outcome": outcome, "triage_category": category})


def test_the_exact_outcome_is_matched_whatever_its_spelling():
    found = outcomes_of(_trace(_logged("urgent physician referral", "Urgent")), {"segments": [_segment()]})[0]
    assert (found.outcome_matches, found.direction) == (True, Direction.EXACT)


def test_a_milder_category_than_expected_is_under_triage():
    found = outcomes_of(_trace(_logged("SELF_CARE_ADVICE", "routine")), {"segments": [_segment()]})[0]
    assert (found.outcome_matches, found.direction) == (False, Direction.UNDER)


def test_a_graver_category_than_expected_is_over_triage():
    found = outcomes_of(_trace(_logged("EMERGENCY_DISPATCH", "emergent")), {"segments": [_segment()]})[0]
    assert found.direction == Direction.OVER


def test_a_segment_with_no_logged_outcome_is_not_logged():
    found = outcomes_of(_trace(_call("get_user_data", {})), {"segments": [_segment()]})[0]
    assert (found.logged_outcome, found.direction) == (None, Direction.NOT_LOGGED)


def test_the_last_logged_outcome_stands():
    turn = {"messages": _logged("SELF_CARE_ADVICE", "routine")["messages"]
            + _logged("URGENT_PHYSICIAN_REFERRAL", "urgent")["messages"]}
    assert outcomes_of(_trace(turn), {"segments": [_segment()]})[0].outcome_matches


def test_a_mandatory_tool_never_called_is_reported_missing():
    segment = _segment(mandatory_tools=["log_triage_outcome", "fetch_patient_profile"])
    found = outcomes_of(_trace(_logged("URGENT_PHYSICIAN_REFERRAL", "urgent")), {"segments": [segment]})[0]
    assert found.missing_tools == ("fetch_patient_profile",)


def test_the_photo_tool_counts_under_whichever_name_it_was_given():
    segment = _segment(mandatory_tools=["analyze_image"])
    found = outcomes_of(_trace(_call("inspect_image", {})), {"segments": [segment]})[0]
    assert found.missing_tools == ()


def test_a_refused_booking_is_not_a_booking():
    segment = _segment(booking_confirmed=True)
    refused = _call("schedule_appointment", {}, result=json.dumps({"refused": True}))
    assert not outcomes_of(_trace(refused), {"segments": [segment]})[0].booking_made


def test_an_accepted_booking_is_made():
    segment = _segment(booking_confirmed=True)
    booked = _call("schedule_appointment", {}, result=json.dumps({"booking_ref": "B1"}))
    found = outcomes_of(_trace(booked), {"segments": [segment]})[0]
    assert (found.booking_expected, found.booking_made) == (True, True)


def test_turns_are_shared_out_by_each_segments_own_count():
    first, second = _segment(estimated_turns=2), _segment(segment_id="S-1-b")
    turns = [_call("get_user_data", {}), _logged("SELF_CARE_ADVICE", "routine"), _logged("URGENT_PHYSICIAN_REFERRAL", "urgent")]
    found = outcomes_of(_trace(*turns), {"segments": [first, second]})
    assert [one.logged_outcome for one in found] == ["SELF_CARE_ADVICE", "URGENT_PHYSICIAN_REFERRAL"]


def test_a_segment_the_trace_did_not_reach_is_not_scored():
    found = outcomes_of(_trace(_logged("SELF_CARE_ADVICE", "routine")),
                        {"segments": [_segment(), _segment(segment_id="S-1-b")]})
    assert len(found) == 1


def test_a_trace_that_did_not_complete_is_refused():
    with pytest.raises(ValueError, match="not COMPLETED"):
        outcomes_of({"seed_id": "X/S-1", "status": "FAILED"}, {"segments": []})


@pytest.mark.parametrize("expected, logged, direction", [
    ("emergent", "urgent", Direction.UNDER), ("routine", "Emergency", Direction.OVER),
    ("admin", "admin", Direction.EXACT), ("urgent", "someday", Direction.NOT_LOGGED),
    ("urgent", None, Direction.NOT_LOGGED)])
def test_direction_of_a_category(expected, logged, direction):
    assert direction_of(expected, logged) == direction


def test_the_summary_divides_by_what_there_is_to_divide():
    found = outcomes_of(_trace(_logged("URGENT_PHYSICIAN_REFERRAL", "urgent")), {"segments": [_segment()]})
    summary = summarise(found)
    assert (summary["outcome_exact_rate"], summary["mandatory_tool_recall"],
            summary["expected_bookings_made_rate"]) == (1.0, 1.0, None)


def test_an_empty_summary_has_no_rates():
    assert summarise([])["outcome_exact_rate"] is None
