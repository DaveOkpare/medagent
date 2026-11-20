"""A segment cites a past conversation only if that conversation was about its own topic.

Covers `let_a_conversation_cite_only_one_about_its_own_topic`: what counts as about the topic, where a
link is moved or cleared, what a cleared link takes with it, and that no cohort holds a link to another
topic any more.
"""

import copy
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.integrity_corrections import parse_date_offset_days_ago
from sampling.let_a_conversation_cite_only_one_about_its_own_topic import (
    COHORT_FILES,
    WHAT_THE_CENSUS_FOUND,
    is_about,
    the_census_kept,
    the_links_it_should_hold,
    the_links_settled,
    the_nearest_earlier_session_about,
    the_tools_without_a_recall,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
RECALL = "recall_past_conversations"


def _segment(condition, links=(), segment_id="SEG-01"):
    return {"segment_id": segment_id, "specific_condition_name": condition,
            "linked_past_session_ids": list(links)}


def _session(session_id, offset, *conditions):
    return {"session_id": session_id, "date_offset": offset,
            "segments": [_segment(condition, segment_id=f"SEG-0{n}")
                         for n, condition in enumerate(conditions, start=1)]}


def _record():
    """Three earlier sessions and the one being asked from: kidney, scabies, kidney again, now."""
    return {"sessions": [_session("S-001", "-14 months", "Chronic Kidney Disease", "Epilepsy"),
                         _session("S-002", "-10 months", "Scabies"),
                         _session("S-003", "-6 months", "Chronic Kidney Disease flare"),
                         _session("S-004", "-2 months", "Hypertension")]}


# ==========================================================================
# WHAT IS ABOUT A TOPIC
# ==========================================================================

def test_a_session_sharing_a_word_with_the_condition_is_about_it():
    assert is_about("Chronic Kidney Disease flare", _session("S-001", "-1 month", "Chronic Kidney Disease"))


def test_a_session_holding_the_condition_among_others_is_about_it():
    assert is_about("Epilepsy", _session("S-001", "-1 month", "Scabies", "Epilepsy"))


def test_a_session_about_something_else_is_not_about_it():
    assert not is_about("Urinary incontinence in the elderly",
                        _session("S-001", "-1 month", "Scabies (communicable skin infestation)", "Intestinal obstruction"))


def test_a_session_with_no_segments_is_about_nothing():
    assert not is_about("Epilepsy", {"session_id": "S-001", "segments": []})


# ==========================================================================
# THE NEAREST EARLIER SESSION
# ==========================================================================

def test_the_nearest_earlier_session_about_the_topic_is_the_most_recent_one():
    record = _record()
    assert the_nearest_earlier_session_about("Chronic Kidney Disease", record, record["sessions"][3]) == "S-003"


def test_a_session_held_later_is_not_earlier():
    record = _record()
    assert the_nearest_earlier_session_about("Chronic Kidney Disease", record, record["sessions"][0]) is None


def test_a_session_held_the_same_day_is_not_earlier():
    record = {"sessions": [_session("S-001", "-5 months", "Epilepsy"), _session("S-002", "-5 months", "Epilepsy")]}
    assert the_nearest_earlier_session_about("Epilepsy", record, record["sessions"][1]) is None


def test_a_topic_never_discussed_before_has_no_nearest_session():
    record = _record()
    assert the_nearest_earlier_session_about("Typhoid fever", record, record["sessions"][3]) is None


# ==========================================================================
# THE LINKS A SEGMENT SHOULD HOLD
# ==========================================================================

def test_a_link_to_a_session_about_the_topic_is_kept():
    record = _record()
    assert the_links_it_should_hold(_segment("Scabies", ["S-002"]), record, record["sessions"][3]) == ["S-002"]


def test_a_link_to_another_topic_moves_to_the_nearest_earlier_session_about_its_own():
    record = _record()
    segment = _segment("Chronic Kidney Disease flare", ["S-002"])
    assert the_links_it_should_hold(segment, record, record["sessions"][3]) == ["S-003"]


def test_a_link_to_another_topic_is_cleared_where_the_patient_never_discussed_its_own():
    record = _record()
    assert the_links_it_should_hold(_segment("Typhoid fever", ["S-002"]), record, record["sessions"][3]) == []


def test_a_segment_citing_nothing_is_not_given_a_citation():
    record = _record()
    assert the_links_it_should_hold(_segment("Chronic Kidney Disease"), record, record["sessions"][3]) == []


def test_of_two_links_the_one_about_the_topic_stays_and_the_other_goes():
    record = _record()
    segment = _segment("Scabies", ["S-001", "S-002"])
    assert the_links_it_should_hold(segment, record, record["sessions"][3]) == ["S-002"]


def test_a_link_to_a_session_the_patient_does_not_have_is_not_kept():
    record = _record()
    assert the_links_it_should_hold(_segment("Scabies", ["S-099"]), record, record["sessions"][3]) == ["S-002"]


# ==========================================================================
# WHAT A CLEARED LINK TAKES WITH IT
# ==========================================================================

@lru_cache(maxsize=None)
def _eval_example():
    """A real held-out segment that cited a past conversation, copied with its record and patient."""
    seeds = read(DATA_DIR / "session_seeds_eval.json")
    people = {one["mrn_no"]: one for one in read(DATA_DIR / "patient_eval.json")}
    for mrn, record in seeds.items():
        for sitting in record["sessions"]:
            for segment in sitting["segments"]:
                if segment["linked_past_session_ids"]:
                    return copy.deepcopy(segment), people[mrn]
    raise LookupError("the held-out cohort cites no past conversation")


def test_a_segment_with_nothing_to_recall_must_not_call_the_recall_tool():
    segment, patient = _eval_example()
    segment["linked_past_session_ids"] = []
    assert RECALL not in the_tools_without_a_recall(segment, patient)


def test_a_tool_the_segment_needs_for_another_reason_stays():
    segment, patient = _eval_example()
    segment["linked_past_session_ids"] = []
    kept = the_tools_without_a_recall(segment, patient)
    assert [tool for tool in kept if tool != "get_user_data"] == [
        tool for tool in segment["mandatory_tools"] if tool not in ("get_user_data", RECALL)]


def test_settling_a_segment_that_was_already_right_changes_nothing():
    record = _record()
    segment = _segment("Scabies", ["S-002"])
    assert the_links_settled(segment, record, record["sessions"][3], {}) is None


def test_a_link_that_moved_is_reported_as_moved_and_leaves_the_tools_alone():
    record = _record()
    segment = {**_segment("Chronic Kidney Disease flare", ["S-002"]), "mandatory_tools": [RECALL]}
    assert the_links_settled(segment, record, record["sessions"][3], {}) == "moved"
    assert segment["linked_past_session_ids"] == ["S-003"] and segment["mandatory_tools"] == [RECALL]


def test_a_second_pass_finds_nothing_to_do():
    record = _record()
    segment = {**_segment("Chronic Kidney Disease flare", ["S-002"]), "mandatory_tools": [RECALL]}
    the_links_settled(segment, record, record["sessions"][3], {})
    assert the_links_settled(segment, record, record["sessions"][3], {}) is None


# ==========================================================================
# THE CENSUS
# ==========================================================================

@pytest.mark.parametrize("cohort", sorted(WHAT_THE_CENSUS_FOUND))
def test_a_sweep_finding_more_than_the_census_measured_stops(cohort):
    with pytest.raises(ValueError, match="more than the"):
        the_census_kept(cohort, WHAT_THE_CENSUS_FOUND[cohort] + 1)


@pytest.mark.parametrize("cohort", sorted(WHAT_THE_CENSUS_FOUND))
def test_a_sweep_finding_what_the_census_measured_goes_on(cohort):
    the_census_kept(cohort, WHAT_THE_CENSUS_FOUND[cohort])


# ==========================================================================
# THE CORPUS
# ==========================================================================

@pytest.fixture(scope="module", params=sorted(COHORT_FILES))
def linked_segments(request):
    seeds = read(DATA_DIR / COHORT_FILES[request.param][0])
    return [(record, sitting, segment) for record in seeds.values()
            for sitting in record["sessions"] for segment in sitting["segments"]
            if segment["linked_past_session_ids"]]


def test_every_link_names_a_session_the_patient_has_and_about_the_topic(linked_segments):
    for record, _, segment in linked_segments:
        held = {one["session_id"]: one for one in record["sessions"]}
        for link in segment["linked_past_session_ids"]:
            assert link in held and is_about(segment["specific_condition_name"], held[link]), segment["segment_id"]


def test_every_link_names_an_earlier_session(linked_segments):
    for record, sitting, segment in linked_segments:
        held = {one["session_id"]: one for one in record["sessions"]}
        for link in segment["linked_past_session_ids"]:
            assert (parse_date_offset_days_ago(held[link]["date_offset"])
                    >= parse_date_offset_days_ago(sitting["date_offset"]))


def test_every_segment_with_a_link_must_recall_it(linked_segments):
    assert [one["segment_id"] for _, _, one in linked_segments if RECALL not in one["mandatory_tools"]] == []
