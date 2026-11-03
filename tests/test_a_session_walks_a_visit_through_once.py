"""A session walks a visit through once.

Covers `let_a_session_walk_a_visit_through_once`: twenty-two first sessions that held the same
conversation about the same single visit twice.
"""

import functools
import json
import pathlib

import pytest

from sampling.add_segment_details import _sibling_note
from sampling.let_a_recap_name_the_topics_its_session_discussed import the_topics_discussed
from sampling.let_a_session_walk_a_visit_through_once import (
    A_CONVERSATION_HELD_TWICE,
    OF_THOSE_HOLDING_THREE,
    SESSIONS_WALKING_A_VISIT_THROUGH_TWICE,
    SESSIONS_WHOSE_BUDGET_IS_THE_SUM_OF_ITS_SEGMENTS,
    the_copies_to_drop,
    the_themes_the_session_discusses,
    what_the_conversation_is,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
SEED_FILES = ("session_seeds.json", "session_seeds_eval.json")
RECAP_FILE = "past_session_summaries.json"
# One of the twenty-two that the pass emptied down to a single segment.
A_SESSION_LEFT_WITH_ONE = ("PT001298", "S-001", "SEG-02")


@functools.lru_cache(maxsize=None)
def seeds():
    both = {}
    for name in SEED_FILES:
        both.update(json.loads((DATA_DIR / name).read_text(encoding="utf-8")))
    return both


@functools.lru_cache(maxsize=None)
def recaps():
    return json.loads((DATA_DIR / RECAP_FILE).read_text(encoding="utf-8"))


def every_session():
    for mrn, record in seeds().items():
        for session in record.get("sessions") or ():
            yield mrn, session


def the_session(row):
    session = next(one for one in seeds()[row.mrn]["sessions"]
                   if one["session_id"] == row.session)
    return session


def a_segment(topic="Urinary Tract Infection", kind="walkthrough", at=1, turns=10, name="SEG-01"):
    return {"segment_id": name, "specific_condition_name": topic, "discussion_type": kind,
            "linked_emr_event_indices": [at], "planned_turns": turns,
            "estimated_turns": turns + 3, "when": {"segment_position": 1}}


def test_two_segments_with_one_topic_type_and_visit_are_one_conversation():
    first, second = a_segment(name="SEG-01"), a_segment(name="SEG-02")
    assert what_the_conversation_is(first) == what_the_conversation_is(second)


def test_the_longer_plan_is_the_copy_that_stays():
    segments = [a_segment(name="SEG-01", turns=18), a_segment(name="SEG-02", turns=39)]
    assert the_copies_to_drop(segments) == ["SEG-01"]


def test_the_first_stays_where_the_plans_tie():
    segments = [a_segment(name="SEG-01", turns=20), a_segment(name="SEG-02", turns=20)]
    assert the_copies_to_drop(segments) == ["SEG-02"]


def test_a_session_holding_three_copies_keeps_one():
    segments = [a_segment(name="SEG-01", turns=8), a_segment(name="SEG-02", turns=44),
                a_segment(name="SEG-03", turns=12)]
    assert the_copies_to_drop(segments) == ["SEG-01", "SEG-03"]


def test_two_segments_differing_in_type_are_two_conversations():
    segments = [a_segment(name="SEG-01"), a_segment(name="SEG-02", kind="educational")]
    assert the_copies_to_drop(segments) == []


def test_two_segments_citing_different_visits_are_two_conversations():
    segments = [a_segment(name="SEG-01", at=1), a_segment(name="SEG-02", at=4)]
    assert the_copies_to_drop(segments) == []


def test_a_session_with_one_segment_drops_nothing():
    assert the_copies_to_drop([a_segment()]) == []


def test_a_session_with_no_segments_drops_nothing():
    assert the_copies_to_drop([]) == []


def test_the_themes_are_the_distinct_types_in_the_order_they_appear():
    segments = [a_segment(name="SEG-01", kind="retrieval"), a_segment(name="SEG-02"),
                a_segment(name="SEG-03", kind="retrieval")]
    assert the_themes_the_session_discusses(segments) == ["retrieval", "walkthrough"]


def test_no_session_in_the_corpus_holds_one_conversation_twice():
    held = [(mrn, session["session_id"], one["segment_id"])
            for mrn, session in every_session()
            for one in the_copies_to_drop(session.get("segments") or [])]
    assert held == [], held


def test_every_session_opens_at_its_first_segment():
    off = [(mrn, session["session_id"])
           for mrn, session in every_session()
           for position, one in enumerate(session.get("segments") or (), start=1)
           if (one.get("when") or {}).get("segment_position") not in (None, position)]
    assert off == [], off[:10]


def test_every_turn_budget_is_the_sum_of_its_segments():
    sessions = list(every_session())
    assert len(sessions) == SESSIONS_WHOSE_BUDGET_IS_THE_SUM_OF_ITS_SEGMENTS
    off = [(mrn, session["session_id"]) for mrn, session in sessions
           if session.get("total_turns")
           != sum(one.get("estimated_turns") or 0 for one in session.get("segments") or ())]
    assert off == [], off[:10]


@pytest.mark.parametrize("row", A_CONVERSATION_HELD_TWICE,
                         ids=lambda row: f"{row.mrn}-{row.session}")
def test_each_thinned_session_holds_the_copies_it_kept(row):
    session = the_session(row)
    assert tuple(one["segment_id"] for one in session["segments"]) == row.kept


@pytest.mark.parametrize("row", A_CONVERSATION_HELD_TWICE,
                         ids=lambda row: f"{row.mrn}-{row.session}")
def test_each_thinned_session_names_the_themes_its_segments_give(row):
    session = the_session(row)
    assert session["themes"] == the_themes_the_session_discusses(session["segments"])


@pytest.mark.parametrize("row", A_CONVERSATION_HELD_TWICE,
                         ids=lambda row: f"{row.mrn}-{row.session}")
def test_no_brief_of_a_thinned_session_names_a_copy_that_went(row):
    session = the_session(row)
    for one in session["segments"]:
        written = one.get("details") or ""
        assert (_sibling_note(one, session) or "") in written
        for gone in row.dropped:
            assert f"{gone} (" not in written


def test_a_session_left_with_one_segment_names_no_siblings():
    mrn, which, segment = A_SESSION_LEFT_WITH_ONE
    session = next(one for one in seeds()[mrn]["sessions"] if one["session_id"] == which)
    assert [one["segment_id"] for one in session["segments"]] == [segment]
    assert "This session also covers" not in session["segments"][0]["details"]


def test_no_recap_in_the_corpus_names_a_topic_its_session_does_not_discuss():
    """The thinning closed thirty-four of these; the whole corpus now holds none."""
    off = []
    for mrn, session in every_session():
        discussed = set(the_topics_discussed(session))
        for one in recaps().get(mrn) or ():
            if one.get("session_id") != session.get("session_id"):
                continue
            stray = [topic for topic in one.get("topics") or () if topic not in discussed]
            if stray:
                off.append((mrn, session["session_id"], stray))
    assert off == [], off[:10]


def test_the_class_the_docstring_counted_is_the_size_it_says():
    assert SESSIONS_WALKING_A_VISIT_THROUGH_TWICE == 22
    assert OF_THOSE_HOLDING_THREE == 1
