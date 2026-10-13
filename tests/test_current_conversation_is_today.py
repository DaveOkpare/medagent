"""Every patient's current conversation is the one happening today."""

import json
from pathlib import Path

import pytest

from sampling.let_the_current_conversation_be_today import (
    A_CITATION_READ_BY_HAND,
    A_CURRENT_CONVERSATION_IS_WITHIN_DAYS,
    TODAY,
    how_long_ago,
    the_live_conversation_of,
    the_most_recent_of,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SEEDS = ("session_seeds.json", "session_seeds_eval.json")


@pytest.fixture(scope="module")
def cohorts():
    """Both cohorts' conversations."""
    return {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in SEEDS}


def _current(sessions):
    return [session for session in sessions if session.get("is_current")]


def test_every_patient_has_exactly_one_current_conversation(cohorts):
    for name, seeds in cohorts.items():
        for mrn, record in seeds.items():
            assert len(_current(record.get("sessions") or [])) == 1, f"{name} {mrn}"


def test_the_current_conversation_is_happening_now(cohorts):
    """A session both happening now and dated last August is the fault this closes."""
    for name, seeds in cohorts.items():
        for mrn, record in seeds.items():
            for session in _current(record.get("sessions") or []):
                assert (how_long_ago(session) or 0.0) <= A_CURRENT_CONVERSATION_IS_WITHIN_DAYS, \
                    f"{name} {mrn}"


def test_the_current_conversation_is_the_most_recent_one(cohorts):
    for name, seeds in cohorts.items():
        for mrn, record in seeds.items():
            sessions = record.get("sessions") or []
            if not sessions:
                continue
            assert _current(sessions)[0] is the_most_recent_of(sessions), f"{name} {mrn}"


def test_no_conversation_is_more_recent_than_the_current_one(cohorts):
    """Dating the first of a tie today put it ahead of a session stored after it."""
    for name, seeds in cohorts.items():
        for mrn, record in seeds.items():
            sessions = record.get("sessions") or []
            if not sessions:
                continue
            ages = [how_long_ago(session) for session in sessions]
            ages = [age for age in ages if age is not None]
            current = how_long_ago(_current(sessions)[0])
            if current is not None and ages:
                assert current == min(ages), f"{name} {mrn}"


def test_the_last_of_a_tie_is_the_most_recent():
    sessions = [{"session_id": "S-001", "date_offset": "-2 months"},
                {"session_id": "S-002", "date_offset": "-1 months"},
                {"session_id": "S-003", "date_offset": "-1 months"}]
    assert the_most_recent_of(sessions)["session_id"] == "S-003"


def test_a_stale_current_conversation_is_moved_to_today():
    sessions = [{"session_id": "S-001", "date_offset": "-2 years", "is_current": False},
                {"session_id": "S-002", "date_offset": "-8 months", "is_current": True}]
    the_live_conversation_of("PT000001", sessions)
    assert sessions[1]["date_offset"] == TODAY
    assert sessions[1]["is_current"] is True


def test_a_flag_on_the_wrong_session_moves_to_the_last_one():
    sessions = [{"session_id": "S-001", "date_offset": "-2 years", "is_current": True},
                {"session_id": "S-002", "date_offset": "-8 months", "is_current": False}]
    the_live_conversation_of("PT000001", sessions)
    assert sessions[0]["is_current"] is False
    assert sessions[1]["is_current"] is True
    assert sessions[1]["date_offset"] == TODAY


def test_a_conversation_already_today_is_left_alone():
    sessions = [{"session_id": "S-001", "date_offset": TODAY, "is_current": True}]
    assert the_live_conversation_of("PT000001", sessions) == {}


def test_a_citation_read_by_hand_is_pointed_at_the_visit_it_is_about():
    """Five conversations cite the first visit on a record where a much later one records the same
    problem. They are named, because every rule tried for them broke more than it fixed."""
    (mrn, session_id, segment_id), wanted = next(iter(A_CITATION_READ_BY_HAND.items()))
    sessions = [{"session_id": session_id, "date_offset": TODAY, "is_current": True,
                 "segments": [{"segment_id": segment_id, "linked_emr_event_indices": [1]}]}]
    the_live_conversation_of(mrn, sessions)
    assert sessions[0]["segments"][0]["linked_emr_event_indices"] == [wanted]


def test_a_citation_nobody_read_is_left_where_it_points():
    sessions = [{"session_id": "S-009", "date_offset": TODAY, "is_current": True,
                 "segments": [{"segment_id": "SEG-01", "linked_emr_event_indices": [1]}]}]
    assert the_live_conversation_of("PT000002", sessions) == {}
    assert sessions[0]["segments"][0]["linked_emr_event_indices"] == [1]


def test_a_patient_with_no_sessions_is_left_alone():
    assert the_live_conversation_of("PT000001", []) == {}


def test_a_session_with_no_readable_offset_is_not_mistaken_for_the_latest():
    sessions = [{"session_id": "S-001", "date_offset": "-3 months"},
                {"session_id": "S-002", "date_offset": None}]
    assert the_most_recent_of(sessions)["session_id"] == "S-001"
