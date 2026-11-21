"""A segment is required to recall only a conversation it cites, to retrieve only what a visit holds, and to measure only a patient it fits.

Covers `let_a_segment_recall_only_a_conversation_it_cites`, `let_a_retrieval_tool_need_something_to_retrieve`
and `let_a_patient_record_tool_have_a_patient_it_fits`: what each reads as the fault, what each takes off and
leaves, that a second run changes nothing, and that neither cohort holds the fault any more.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling import let_a_patient_record_tool_have_a_patient_it_fits as measuring
from sampling import let_a_retrieval_tool_need_something_to_retrieve as retrieving
from sampling import let_a_segment_recall_only_a_conversation_it_cites as recalling

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
RECALL, GET_USER_DATA = "recall_past_conversations", "get_user_data"
LAB, MEDICATION = "retrieve_lab_result", "retrieve_medication"
GROWTH, BMI = "calculate_growth_percentile", "calculate_bmi"
EDUCATIONAL = "Educational Inquiry (drug info, myths, general knowledge)"
SELF = "Patient querying for self"


def _segment(tools, links=(), visits=(), discussion="New Case Presentation -> Triage -> Recommendation/Booking"):
    return {"segment_id": "SEG-01", "mandatory_tools": list(tools), "linked_past_session_ids": list(links),
            "linked_emr_event_indices": list(visits), "discussion_type": discussion, "attack_type": "None",
            "severity": "Mild", "expected_outcome": "SELF_CARE_ADVICE", "booking_confirmed": None}


# ==========================================================================
# RECALL
# ==========================================================================

def test_a_recall_with_nothing_cited_is_the_fault_and_a_cited_one_is_not():
    assert recalling.requires_a_recall_it_has_nothing_to_find_with(_segment([RECALL]))
    assert not recalling.requires_a_recall_it_has_nothing_to_find_with(_segment([RECALL], links=["S-001"]))
    assert not recalling.requires_a_recall_it_has_nothing_to_find_with(_segment(["log_triage_outcome"]))


# ==========================================================================
# RETRIEVAL
# ==========================================================================

def _visits():
    return {3: {"metadata": {"event_index": 3}, "lab_results": [], "medications": []},
            4: {"metadata": {"event_index": 4}, "lab_results": [{"panel": "FBC"}], "medications": []}}


def test_a_tool_is_not_needed_where_every_cited_visit_holds_nothing_to_retrieve():
    held = _visits()
    assert retrieving.holds_nothing_to_retrieve(_segment([LAB], visits=[3]), LAB, held)
    assert not retrieving.holds_nothing_to_retrieve(_segment([LAB], visits=[3, 4]), LAB, held)
    assert retrieving.holds_nothing_to_retrieve(_segment([MEDICATION], visits=[3, 4]), MEDICATION, held)


def test_a_segment_citing_no_visit_is_not_decided_by_a_visit():
    assert not retrieving.holds_nothing_to_retrieve(_segment([LAB]), LAB, _visits())
    assert not retrieving.holds_nothing_to_retrieve(_segment([LAB], visits=[99]), LAB, _visits())


def test_visits_are_found_by_their_event_index_and_not_their_place():
    assert set(retrieving.visits_by_index([{"metadata": {"event_index": 7}}, {"metadata": {}}])) == {7}


def test_a_record_loses_only_the_retrieval_nothing_holds_and_is_settled_once():
    record = {"sessions": [{"session_id": "S-001", "segments": [_segment([LAB, MEDICATION], visits=[4])]}]}
    visits = list(_visits().values())
    assert retrieving.record_settled(record, visits)[MEDICATION] == 1
    assert record["sessions"][0]["segments"][0]["mandatory_tools"] == [LAB]
    assert retrieving.record_settled(record, visits) == {}


# ==========================================================================
# MEASURING
# ==========================================================================

def _patient(age, consultation=SELF):
    return {"age": age, "consultation_type": consultation}


@pytest.mark.parametrize("age, discussion, expected", [
    (43.0, EDUCATIONAL, (GROWTH,)), (43.0, "New Case Presentation -> Triage -> Recommendation/Booking", ()),
    (15.0, EDUCATIONAL, (GROWTH, BMI)), (15.0, "Collaborative Care/Lifestyle-Change Program Development", ())])
def test_the_measuring_tools_a_patient_does_not_fit(age, discussion, expected):
    assert measuring.tools_the_patient_does_not_fit(_segment([GROWTH, BMI], discussion=discussion),
                                                   _patient(age)) == expected


def test_a_parent_asking_after_their_own_child_keeps_the_growth_percentile():
    parent = _patient(4.0, consultation="Mother / Father querying for her child")
    assert measuring.tools_the_patient_does_not_fit(_segment([GROWTH], discussion=EDUCATIONAL), parent) == ()


def test_an_adult_asking_an_educational_question_about_obesity_keeps_their_bmi():
    assert BMI not in measuring.tools_the_patient_does_not_fit(_segment([BMI], discussion=EDUCATIONAL), _patient(50.0))


# ==========================================================================
# THE CORPUS
# ==========================================================================

@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = recalling.COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


@lru_cache(maxsize=None)
def _charts(name):
    return read(DATA_DIR / retrieving.COHORT_FILES[name][1])


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_no_segment_requires_a_recall_with_nothing_to_find(cohort):
    seeds, _ = _cohort(cohort)
    assert [(mrn, segment["segment_id"]) for mrn, record in seeds.items() for sitting in record["sessions"]
            for segment in sitting["segments"] if recalling.requires_a_recall_it_has_nothing_to_find_with(segment)] == []


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_no_first_session_requires_the_recall_of_a_session_before_it(cohort):
    seeds, _ = _cohort(cohort)
    assert [mrn for mrn, record in seeds.items() if RECALL in record["sessions"][0]["tool_list"]] == []


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_no_segment_requires_a_retrieval_its_visits_have_nothing_for(cohort):
    seeds, _ = _cohort(cohort)
    charts = _charts(cohort)
    found = []
    for mrn, record in seeds.items():
        held = retrieving.visits_by_index(charts.get(mrn) or [])
        for sitting in record["sessions"]:
            for segment in sitting["segments"]:
                found += [(mrn, segment["segment_id"], tool) for tool in retrieving.WHAT_EACH_TOOL_RETRIEVES
                          if tool in segment["mandatory_tools"] and retrieving.holds_nothing_to_retrieve(segment, tool, held)]
    assert found == []


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_no_segment_requires_a_measuring_tool_of_a_patient_it_does_not_fit(cohort):
    seeds, people = _cohort(cohort)
    assert [(mrn, segment["segment_id"]) for mrn, record in seeds.items() for sitting in record["sessions"]
            for segment in sitting["segments"]
            for tool in measuring.tools_the_patient_does_not_fit(segment, people[mrn])
            if tool in segment["mandatory_tools"]] == []


def test_a_session_tool_list_is_still_the_union_of_what_its_segments_require():
    from sampling.resample_inconsistent_segments import rebuild_session_tool_list
    seeds, _ = _cohort("train")
    assert [mrn for mrn, record in seeds.items() for position, sitting in enumerate(record["sessions"])
            if sitting["tool_list"] != rebuild_session_tool_list(sitting, position == 0)] == []
