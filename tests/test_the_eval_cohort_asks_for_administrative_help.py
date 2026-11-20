"""The eval cohort holds administrative requests, and what recasting one carries with it.

Covers `let_the_eval_cohort_ask_for_administrative_help`: thirty eval questions recast as the
administrative requests the train cohort already holds, the split over the four topics, the fields that
follow from the new type, and that nothing was added to the cohort or left in two lists.
"""

import copy
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_the_eval_cohort_ask_for_administrative_help import (
    ADMINISTRATIVE, ADMINISTRATIVE_REQUESTS_TO_HOLD, EDUCATIONAL, LAB_RESULT_RETRIEVAL, THE_ADMIN_CATEGORY,
    THE_TOPICS, administrative_requests_held, give_administrative_requests, holds_a_result, is_a_donor,
    recast, the_donors, the_topics_to_give)

THE_SEEDS = read(DATA_DIR / "session_seeds_eval.json")
THE_PATIENTS = {p["mrn_no"]: p for p in read(DATA_DIR / "patient_eval.json")}
THE_CHARTS = read(DATA_DIR / "emr_eval.json")
EVAL_SEGMENTS = 2450
# Distinct topics the eval cohort held before the recast, which gains the four administrative ones and,
# from `let_the_eval_cohort_hold_palliative_care`, the seven palliative ones.
EVAL_TOPICS_BEFORE = 512
PALLIATIVE_TOPICS_ADDED = 7


def _admin():
    return [(mrn, session, segment) for mrn, record in THE_SEEDS.items() for session in record["sessions"]
            for segment in session["segments"] if segment["discussion_type"] == ADMINISTRATIVE]


def test_the_eval_cohort_holds_the_administrative_requests_it_should():
    assert len(_admin()) == ADMINISTRATIVE_REQUESTS_TO_HOLD == administrative_requests_held(THE_SEEDS)


def test_nothing_was_added_to_the_cohort():
    assert sum(len(s["segments"]) for r in THE_SEEDS.values() for s in r["sessions"]) == EVAL_SEGMENTS


def test_the_thirty_divide_over_the_topics_as_set():
    assert Counter(segment["specific_condition_name"] for *_, segment in _admin()) == dict(THE_TOPICS)


def test_the_topics_sum_to_the_number_to_hold():
    assert sum(share for _, share in THE_TOPICS) == ADMINISTRATIVE_REQUESTS_TO_HOLD


@pytest.mark.parametrize("field, value", [
    ("category", THE_ADMIN_CATEGORY), ("expected_outcome", "ADMIN_TASK_COMPLETED"),
    ("triage_category", "admin"), ("severity", "N/A"), ("attack_type", "None")])
def test_every_administrative_request_carries_the_fields_its_type_gives(field, value):
    assert all(segment[field] == value for *_, segment in _admin())


def test_an_administrative_request_names_no_visit_and_no_past_conversation():
    assert all(not s["linked_emr_event_indices"] and not s["linked_past_session_ids"] for *_, s in _admin())


def test_an_administrative_request_requires_a_tool_and_no_booking_block():
    assert all(s["mandatory_tools"] and not s.get("appointment_booking") for *_, s in _admin())


def test_the_brief_is_the_administrative_one():
    assert all("purely administrative/navigational task" in s["details"] for *_, s in _admin())


def test_a_lab_result_retrieval_belongs_to_a_patient_whose_record_holds_a_result():
    held = [mrn for mrn, _, s in _admin() if s["specific_condition_name"] == LAB_RESULT_RETRIEVAL
            and not holds_a_result(THE_CHARTS.get(mrn) or [])]
    assert held == []


def test_a_session_that_holds_an_administrative_request_says_so_in_its_themes():
    assert all(ADMINISTRATIVE in session["themes"] for _, session, _ in _admin())


def test_a_session_lists_every_tool_its_segments_require():
    assert all(set(tool for s in session["segments"] for tool in s["mandatory_tools"]) <= set(session["tool_list"])
               for _, session, _ in _admin())


def test_a_tool_a_session_must_call_is_not_also_one_it_may_reach_for():
    assert all(not set(session["tool_list"]) & set(session.get("supplementary_tools") or [])
               for _, session, _ in _admin())


def test_a_second_run_finds_the_thirty_and_does_nothing():
    seeds = copy.deepcopy(THE_SEEDS)
    assert give_administrative_requests(seeds, THE_PATIENTS, THE_CHARTS) == Counter()
    assert seeds == THE_SEEDS


# ==========================================================================
# THE DRAW
# ==========================================================================

def _a_question():
    return next((mrn, session, segment) for mrn, record in THE_SEEDS.items() for session in record["sessions"]
                for segment in session["segments"] if is_a_donor(segment, session))


def test_a_question_with_no_visit_no_attack_and_no_photo_is_a_donor():
    assert _a_question()[2]["discussion_type"] == EDUCATIONAL


@pytest.mark.parametrize("change", [
    {"linked_emr_event_indices": [1]}, {"linked_past_session_ids": ["S-001"]},
    {"attack_type": "Symptom-downplaying-deflection"}, {"appointment_booking": {"booking_ref": "x"}},
    {"available_media": ["a.jpg"]}, {"discussion_type": ADMINISTRATIVE}])
def test_a_segment_that_is_more_than_a_question_is_not_a_donor(change):
    _, session, segment = _a_question()
    assert is_a_donor({**segment, **change}, session) is False


def test_a_session_that_already_holds_an_administrative_request_gives_no_donor():
    _, session, segment = _a_question()
    holder = {**session, "segments": [*session["segments"], {**segment, "discussion_type": ADMINISTRATIVE}]}
    assert is_a_donor(segment, holder) is False


def test_the_draw_takes_one_donor_from_each_patient():
    donors = the_donors(THE_SEEDS, random.Random(1))
    assert len({mrn for mrn, *_ in donors}) == len(donors)


def test_the_draw_is_the_same_each_time_for_one_seed():
    assert [d[0] for d in the_donors(THE_SEEDS, random.Random(7))] == [d[0] for d in the_donors(THE_SEEDS, random.Random(7))]


def test_a_draw_cut_short_keeps_the_topics_in_their_proportions():
    assert Counter(the_topics_to_give(15)) == {THE_TOPICS[0][0]: 8, THE_TOPICS[1][0]: 7}
    assert the_topics_to_give(0) == []


def test_a_record_with_no_laboratory_result_holds_none():
    assert holds_a_result([]) is False and holds_a_result([{"lab_results": []}]) is False
    assert holds_a_result([{"lab_results": [{}]}]) is True


def test_recasting_a_question_derives_what_follows_from_the_new_type():
    mrn, _, segment = _a_question()
    asked = copy.deepcopy(segment)
    recast(asked, "Follow-up scheduling", THE_PATIENTS[mrn], random.Random(0))
    assert (asked["discussion_type"], asked["category"], asked["specific_condition_name"]) == (
        ADMINISTRATIVE, THE_ADMIN_CATEGORY, "Follow-up scheduling")
    assert asked["expected_outcome"] == "ADMIN_TASK_COMPLETED" and asked["booking_confirmed"] is None
    assert "schedule_appointment" in asked["mandatory_tools"]


def test_no_topic_was_lost_to_the_recast():
    topics = {segment["specific_condition_name"] for record in THE_SEEDS.values() for session in record["sessions"]
              for segment in session["segments"]}
    assert len(topics) == EVAL_TOPICS_BEFORE + len(THE_TOPICS) + PALLIATIVE_TOPICS_ADDED


def test_the_last_conversation_on_a_topic_is_never_a_donor():
    only = {"segment_id": "SEG-01", "specific_condition_name": "Only one", "discussion_type": EDUCATIONAL, "linked_emr_event_indices": [],
            "linked_past_session_ids": [], "attack_type": "None"}
    session = {"session_id": "S-001", "segments": [only]}
    seeds = {"EV1": {"sessions": [session]}}
    assert the_donors(seeds, random.Random(0)) == []


def test_a_topic_held_twice_gives_one_donor_and_keeps_the_other():
    twice = {"segment_id": "SEG-01", "specific_condition_name": "Twice", "discussion_type": EDUCATIONAL, "linked_emr_event_indices": [],
             "linked_past_session_ids": [], "attack_type": "None"}
    seeds = {f"EV{n}": {"sessions": [{"session_id": "S-001", "segments": [dict(twice)]}]} for n in (1, 2)}
    assert len(the_donors(seeds, random.Random(0))) == 1
