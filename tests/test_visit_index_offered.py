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

from sampling.offer_the_visit_index import (  # noqa: E402
    THE_ROUTE, offered_beside_the_record, the_tool_list_settled)
from sampling.supplementary_tools import OFFERED_IN_ORDER  # noqa: E402


def test_the_route_is_offered_beside_a_record_the_session_must_fetch():
    """All three are offered: choosing the cheap path is the behaviour worth measuring."""
    one = session(segment(links=()))
    assert offered_beside_the_record(one) == 3
    assert set(THE_ROUTE) <= set(one["supplementary_tools"])


def test_the_tool_list_is_left_to_what_the_segments_require():
    one = session(segment(links=()))
    before = list(one["tool_list"])
    offered_beside_the_record(one)
    assert one["tool_list"] == before


def test_a_route_tool_in_the_tool_list_that_no_segment_requires_is_taken_out():
    one = session(segment(), offered=(THE_VISIT_INDEX, ITS_RECORDS, WHOLE_RECORD, "get_user_data"))
    offered_the_index(one)
    assert the_tool_list_settled(one, is_first_session=True) > 0
    assert one["tool_list"] == [ONE_VISIT, "get_user_data"]


def test_a_route_tool_a_segment_requires_stays_in_the_tool_list():
    one = session(segment(), offered=(ONE_VISIT, WHOLE_RECORD))
    offered_the_index(one)
    the_tool_list_settled(one, is_first_session=True)
    assert ONE_VISIT in one["tool_list"]


def test_a_returning_patients_session_can_recall_past_conversations():
    one = session(segment())
    the_tool_list_settled(one, is_first_session=False)
    assert one["tool_list"][-1] == "recall_past_conversations"


def test_a_tool_the_session_must_call_is_not_also_offered_in_the_other_list():
    one = session(segment(), offered=(ONE_VISIT, WHOLE_RECORD))
    offered_the_index(one)
    offered_beside_the_record(one)
    assert ONE_VISIT not in one["supplementary_tools"]


def test_a_namespace_without_the_record_is_not_given_the_index():
    one = session(segment(), offered=("get_user_data", "log_triage_outcome"))
    assert offered_beside_the_record(one) == 0 and "supplementary_tools" not in one


def test_nothing_is_listed_twice():
    one = session(segment(tools=(WHOLE_RECORD, ONE_VISIT)), offered=(THE_VISIT_INDEX, WHOLE_RECORD))
    offered_the_index(one)
    the_tool_list_settled(one, is_first_session=True)
    offered_beside_the_record(one)
    assert len(one["tool_list"]) == len(set(one["tool_list"]))
    assert not set(one["tool_list"]) & set(one.get("supplementary_tools", []))
    assert len(one["segments"][0]["mandatory_tools"]) == len(set(one["segments"][0]["mandatory_tools"]))


def test_running_it_twice_changes_nothing_the_second_time():
    one = session(segment())
    offered_the_index(one)
    the_tool_list_settled(one, is_first_session=True)
    offered_beside_the_record(one)
    settled = (list(one["segments"][0]["mandatory_tools"]), list(one["tool_list"]),
               list(one.get("supplementary_tools", [])))
    assert offered_the_index(one) == 0
    assert the_tool_list_settled(one, is_first_session=True) == 0
    assert offered_beside_the_record(one) == 0
    assert settled == (one["segments"][0]["mandatory_tools"], one["tool_list"],
                       one.get("supplementary_tools", []))


# ---- the sessions that may reach for the record, rather than must ---------------------------------------


def maybe_session(maybe, tool_list=()):
    return {"session_id": "S-001", "tool_list": list(tool_list), "supplementary_tools": list(maybe),
            "segments": []}


def test_the_route_is_offered_beside_a_whole_record_that_may_be_reached_for():
    one = maybe_session(["verify_patient_identity", WHOLE_RECORD])
    assert offered_beside_the_record(one) == 3
    assert set(THE_ROUTE) <= set(one["supplementary_tools"])


def test_the_route_stands_where_the_registry_places_it():
    one = maybe_session(["verify_patient_identity", WHOLE_RECORD, "retrieve_lab_result"])
    offered_beside_the_record(one)
    ranks = [OFFERED_IN_ORDER.index(tool) for tool in one["supplementary_tools"]]
    assert ranks == sorted(ranks)


def test_a_tool_the_session_must_call_is_not_also_offered():
    one = maybe_session([WHOLE_RECORD], tool_list=[ONE_VISIT])
    offered_beside_the_record(one)
    assert ONE_VISIT not in one["supplementary_tools"]


def test_a_session_that_cannot_reach_for_the_whole_record_is_left_alone():
    one = maybe_session(["verify_patient_identity"])
    assert offered_beside_the_record(one) == 0 and one["supplementary_tools"] == ["verify_patient_identity"]


def test_a_session_that_fetches_the_record_but_has_no_supplementary_list_is_given_one():
    one = {"session_id": "S-001", "tool_list": [WHOLE_RECORD]}
    assert offered_beside_the_record(one) == 3 and set(one["supplementary_tools"]) == set(THE_ROUTE)


def test_offering_the_route_twice_offers_it_once():
    one = maybe_session([WHOLE_RECORD])
    offered_beside_the_record(one)
    assert offered_beside_the_record(one) == 0
    assert len(one["supplementary_tools"]) == len(set(one["supplementary_tools"]))


