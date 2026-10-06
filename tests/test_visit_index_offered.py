"""Putting the visit index in front of the whole record, where a segment knows its visit."""

from sampling.offer_the_visit_index import (
    ITS_RECORDS,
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


def test_the_visit_replaces_the_whole_record_fetch():
    """What the segment cannot be done without is that visit, not the route to it."""
    one = session(segment())
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [ONE_VISIT, "get_user_data"]


def test_the_visit_stands_where_the_fetch_stood():
    one = session(segment(tools=("verify_patient_identity", WHOLE_RECORD, "log_triage_outcome")))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [
        "verify_patient_identity", ONE_VISIT, "log_triage_outcome"]


def test_the_index_is_not_required_of_a_segment():
    """Requiring it would grade a sequence; it is offered instead, and may be skipped."""
    one = session(segment())
    offered_the_index(one)
    assert THE_VISIT_INDEX not in one["segments"][0]["mandatory_tools"]


def test_a_segment_already_asking_for_the_index_stops_requiring_it():
    one = session(segment(tools=(THE_VISIT_INDEX, ONE_VISIT, "get_user_data")))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [ONE_VISIT, "get_user_data"]


def test_a_segment_naming_no_visit_keeps_the_whole_record_fetch():
    one = session(segment(links=()))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"] == [WHOLE_RECORD, "get_user_data"]


def test_the_other_tools_of_a_segment_are_untouched():
    one = session(segment(tools=(WHOLE_RECORD, "log_triage_outcome", "update_user_data")))
    offered_the_index(one)
    assert one["segments"][0]["mandatory_tools"][-2:] == ["log_triage_outcome", "update_user_data"]


# ---- what the session is offered -----------------------------------------------------------------------


def test_the_namespace_gains_the_index_and_the_visit_without_losing_the_record():
    """All three are offered: choosing the cheap path is the behaviour worth measuring."""
    one = session(segment())
    offered_the_index(one)
    assert one["tool_list"] == [THE_VISIT_INDEX, ONE_VISIT, ITS_RECORDS, WHOLE_RECORD, "get_user_data"]


def test_a_namespace_without_the_record_is_not_given_the_index():
    one = session(segment(), offered=("get_user_data", "log_triage_outcome"))
    offered_the_index(one)
    assert one["tool_list"] == ["get_user_data", "log_triage_outcome"]


def test_the_records_fetch_is_offered_too():
    one = session(segment())
    offered_the_index(one)
    assert ITS_RECORDS in one["tool_list"] and ITS_RECORDS not in one["segments"][0]["mandatory_tools"]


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
