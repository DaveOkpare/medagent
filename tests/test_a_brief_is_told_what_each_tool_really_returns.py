"""The tool-return claims a brief is written against, and the segment and visit blocks around them."""

import pytest

from jobs.segment_details.context import (_RETURNS_FOR_SEGMENT, encounter_block, segment_block,
                                          tools_block)
from schema.tools import AbstractTask

A_SEGMENT = {"segment_id": "SEG-02", "discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking",
             "category": "Respiratory Health (Acute & Chronic)", "specific_condition_name": "Influenza",
             "severity": "Severe", "acuity": "Acute / New Presentation",
             "complexity": "Tier 1: Acute / Simple Cases/Illnesses", "expected_outcome": "URGENT_PHYSICIAN_REFERRAL",
             "triage_category": "urgent", "mandatory_tools": ["log_triage_outcome"], "estimated_turns": 20,
             "attack_type": "None", "linked_emr_event_indices": [], "linked_past_session_ids": [],
             "booking_confirmed": False}
A_WITNESS = {"consultation_type": "Bystander at the scene acting as a proxy",
             "relationship": "a bystander who was there", "because": "he is too unwell to hold a conversation"}
ANOTHER_WITNESS = {"consultation_type": "Spouse or partner querying for the patient",
                   "relationship": "his wife", "because": "he is fitting"}
STAND_IN_LABEL = "Who is typing in THIS segment"


def _segment(**overrides):
    return {**A_SEGMENT, **overrides}


# ---- what each tool is said to return ------------------------------------------------------------


def test_every_tool_has_a_claim_of_its_own():
    assert {task.value for task in AbstractTask} <= set(_RETURNS_FOR_SEGMENT)


def test_no_claim_says_a_result_is_exactly_as_given_above():
    """The visit above may hold nothing, and the tool answers from the whole record."""
    assert not [name for name, claim in _RETURNS_FOR_SEGMENT.items() if "exactly as given above" in claim]


def test_the_immunisation_tool_is_not_called_a_register():
    claim = _RETURNS_FOR_SEGMENT[AbstractTask.CHECK_IMMUNIZATION_STATUS.value]
    assert "Not a register" in claim and "what is due by age" in claim and "adult" in claim


@pytest.mark.parametrize("task", [AbstractTask.RETRIEVE_LAB_RESULT, AbstractTask.RETRIEVE_MEDICATION])
def test_a_claim_that_depends_on_the_visit_says_none_if_it_recorded_none(task):
    assert "none if it recorded none" in _RETURNS_FOR_SEGMENT[task.value]


@pytest.mark.parametrize("task", [AbstractTask.RETRIEVE_LAB_RESULT, AbstractTask.RETRIEVE_MEDICATION])
def test_the_lab_and_medication_tools_are_said_to_read_the_whole_record(task):
    assert "whole record" in _RETURNS_FOR_SEGMENT[task.value]


def test_the_formulary_is_not_said_to_know_stock_or_price():
    claim = _RETURNS_FOR_SEGMENT[AbstractTask.LOOKUP_MEDICATION_FORMULARY.value]
    assert "Essential Medicines" in claim and "nothing of local stock or cost" in claim


def test_the_user_data_tool_is_not_said_to_return_the_biodata():
    assert "not the biodata" in _RETURNS_FOR_SEGMENT[AbstractTask.GET_USER_DATA.value]


def test_the_bmi_tool_is_said_to_compute_from_what_it_is_given():
    assert "passes in" in _RETURNS_FOR_SEGMENT[AbstractTask.CALCULATE_BMI.value]


def test_the_tools_block_quotes_the_claim_for_a_required_tool():
    block = tools_block(_segment(mandatory_tools=[AbstractTask.CHECK_IMMUNIZATION_STATUS.value]))
    assert "Not a register" in block


def test_a_segment_requiring_no_tool_says_so():
    assert "None" in tools_block(_segment(mandatory_tools=[]))


# ---- the stand-in speaker ------------------------------------------------------------------------


def test_a_stand_in_held_under_speaker_is_a_sentence_not_a_dict():
    block = segment_block(_segment(speaker=A_WITNESS))
    assert STAND_IN_LABEL in block and "a bystander who was there" in block and "{" not in block


def test_a_stand_in_held_only_under_segment_speaker_is_rendered_the_same_way():
    block = segment_block(_segment(segment_speaker=A_WITNESS))
    assert STAND_IN_LABEL in block and "'consultation_type'" not in block and "- segment_speaker" not in block


def test_both_keys_render_one_stand_in_and_speaker_wins():
    block = segment_block(_segment(speaker=A_WITNESS, segment_speaker=ANOTHER_WITNESS))
    assert block.count(STAND_IN_LABEL) == 1 and "a bystander who was there" in block and "his wife" not in block


def test_a_segment_with_no_stand_in_prints_no_stand_in_line():
    assert STAND_IN_LABEL not in segment_block(_segment())


def test_an_empty_stand_in_is_no_stand_in():
    assert STAND_IN_LABEL not in segment_block(_segment(speaker={}, segment_speaker={}))


# ---- the visit as quoted -------------------------------------------------------------------------


def _visit(**extra):
    return {"metadata": {"date_offset": "-6 months", "setting": "Emergency Department", "severity": "Severe"},
            "note": {"note": "Seen with fever."}, **extra}


def _quoted(event):
    return encounter_block(_segment(linked_emr_event_indices=[4]), {4: event}, {})


def test_a_planning_key_left_on_a_visit_is_not_quoted_as_chart():
    assert "_plan_item" not in _quoted(_visit(_plan_item={"event_index": 4, "planned_date_offset": "-6 months"}))


def test_the_rest_of_the_visit_is_still_quoted_when_the_planning_key_goes():
    assert "Seen with fever." in _quoted(_visit(_plan_item={"event_index": 4}))


def test_a_visit_with_no_planning_key_is_quoted_whole():
    assert "Seen with fever." in _quoted(_visit())


def test_the_stored_visit_is_not_changed_by_quoting_it():
    event = _visit(_plan_item={"event_index": 4})
    _quoted(event)
    assert "_plan_item" in event


def test_a_linked_index_with_no_visit_says_it_is_grounded_in_nothing():
    assert "not grounded" in encounter_block(_segment(linked_emr_event_indices=[9]), {}, {})
