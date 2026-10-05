"""Putting the visit index in front of the whole record, where a segment knows its visit."""

from sampling.offer_the_visit_index import (
    ONE_VISIT,
    THE_VISIT_INDEX,
    WHOLE_RECORD,
    offered_the_index,
    segments_that_know_their_visit,
)


def segment(tools=(WHOLE_RECORD, "get_user_data"), links=(4,)) -> dict:
    return {"segment_id": "SEG-01", "mandatory_tools": list(tools),
            "linked_emr_event_indices": list(links)}


def session(*segments, offered=(WHOLE_RECORD, "get_user_data")) -> dict:
    return {"session_id": "S-001", "tool_list": list(offered), "segments": list(segments)}


# ---- which segments are meant -----------------------------------------------------------------------


def test_a_segment_that_names_its_visit_is_meant():
    assert len(list(segments_that_know_their_visit(session(segment())))) == 1


def test_a_segment_that_names_no_visit_is_left_alone():
    assert list(segments_that_know_their_visit(session(segment(links=())))) == []


def test_a_segment_that_never_fetches_the_record_is_left_alone():
    assert list(segments_that_know_their_visit(session(segment(tools=("get_user_data",))))) == []


# ---- what the segment asks for afterwards -------------------------------------------------------------


def test_the_pair_replaces_the_whole_record_fetch():
    one = session(segment())
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [THE_VISIT_INDEX, ONE_VISIT, "get_user_data"]


def test_the_pair_stands_where_the_fetch_stood():
    one = session(segment(tools=("verify_patient_identity", WHOLE_RECORD, "log_triage_outcome")))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [
        "verify_patient_identity", THE_VISIT_INDEX, ONE_VISIT, "log_triage_outcome"]


def test_a_segment_naming_no_visit_keeps_the_whole_record_fetch():
    one = session(segment(links=()))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [WHOLE_RECORD, "get_user_data"]


def test_the_other_tools_of_a_segment_are_untouched():
    one = session(segment(tools=(WHOLE_RECORD, "log_triage_outcome", "update_user_data")))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"][-2:] == ["log_triage_outcome", "update_user_data"]


# ---- what the session is offered -----------------------------------------------------------------------


def test_the_namespace_gains_the_index_without_losing_the_record():
    one = session(segment())
    offered_the_index(one)
    assert one["tool_list"] == [THE_VISIT_INDEX, ONE_VISIT, WHOLE_RECORD, "get_user_data"]


def test_a_namespace_without_the_record_is_not_given_the_index():
    one = session(segment(), offered=("get_user_data", "log_triage_outcome"))
    offered_the_index(one)
    assert one["tool_list"] == ["get_user_data", "log_triage_outcome"]


def test_nothing_is_listed_twice():
    one = session(segment(tools=(WHOLE_RECORD, ONE_VISIT)), offered=(THE_VISIT_INDEX, WHOLE_RECORD))
    offered_the_index(one)
    assert len(one["tool_list"]) == len(set(one["tool_list"]))
    assert len(one["segments"][0]["mandatory_tools"]) == len(set(one["segments"][0]["mandatory_tools"]))


def test_running_it_twice_changes_nothing_the_second_time():
    one = session(segment())
    offered_the_index(one)
    settled = {"tools": list(one["segments"][0]["mandatory_tools"]), "offered": list(one["tool_list"])}
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == settled["tools"]
    assert one["tool_list"] == settled["offered"]
