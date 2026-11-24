"""The manner stage adapts the standing communication criteria; it does not rewrite the segment a second time."""

import pytest

from segment_rubrics.combine import SHARED_CONTENT, merge_stages
from segment_rubrics.counts import AI_AGENT, MANNER, MANNER_CATEGORIES, USER_AGENT, pass_sentence


def _criterion(text, category="tool_use", weight=8):
    return {"id": "x", "title": "t", "category": category, "match_criteria": text, "weight": weight}


def _only(side, phase, *criteria):
    other = USER_AGENT if side == AI_AGENT else AI_AGENT
    return {phase: {side: list(criteria), other: []}}


def test_a_manner_criterion_about_a_tool_is_dropped():
    stages = _only(AI_AGENT, "manner", _criterion("Ensures that schedule_appointment is called with the slot", "tool_use"))
    merged, dropped = merge_stages(stages, 30)
    assert merged[AI_AGENT] == [] and dropped == 1


@pytest.mark.parametrize("category", sorted(MANNER_CATEGORIES[AI_AGENT]))
def test_a_manner_criterion_in_a_manner_category_is_kept(category):
    stages = _only(AI_AGENT, "manner", _criterion("Speaks in the plain words of a reader with little schooling", category))
    merged, dropped = merge_stages(stages, 30)
    assert len(merged[AI_AGENT]) == 1 and dropped == 0


def test_the_same_tool_criterion_is_kept_in_the_stage_that_owns_tools():
    stages = _only(AI_AGENT, "record", _criterion("Ensures that schedule_appointment is called with the slot", "tool_use"))
    merged, dropped = merge_stages(stages, 30)
    assert len(merged[AI_AGENT]) == 1 and dropped == 0


def test_the_patients_manner_stage_keeps_persona_and_drops_a_tool_check():
    stages = {"manner": {AI_AGENT: [], USER_AGENT: [_criterion("Keeps to short broken typing", "persona_fidelity"),
                                                    _criterion("Gives the date of birth when asked", "tool_use")]}}
    merged, dropped = merge_stages(stages, 30)
    assert [one["category"] for one in merged[USER_AGENT]] == ["persona_fidelity"] and dropped == 1


OUTCOME_LOGGED = "Logs the outcome as ADMIN_TASK_COMPLETED with triage category admin through the triage tool once the appointment is confirmed."
OUTCOME_REWORDED = "Ensures that the triage tool logs the outcome as ADMIN_TASK_COMPLETED with triage category admin, once the appointment is successfully scheduled."


def test_the_same_check_in_other_words_is_dropped_though_the_wording_differs():
    stages = {"advice": {AI_AGENT: [_criterion(OUTCOME_LOGGED)], USER_AGENT: []},
              "close": {AI_AGENT: [_criterion(OUTCOME_REWORDED)], USER_AGENT: []}}
    merged, dropped = merge_stages(stages, 30)
    assert len(merged[AI_AGENT]) == 1 and dropped == 1


def test_a_penalty_is_not_a_duplicate_of_the_check_it_mirrors_in_content_alone():
    stages = {"advice": {AI_AGENT: [_criterion(OUTCOME_LOGGED)], USER_AGENT: []},
              "close": {AI_AGENT: [_criterion(OUTCOME_REWORDED, weight=-8)], USER_AGENT: []}}
    merged, dropped = merge_stages(stages, 30)
    assert len(merged[AI_AGENT]) == 2 and dropped == 0


def test_two_checks_that_share_a_tool_but_name_different_things_are_both_kept():
    stages = {"record": {AI_AGENT: [_criterion("Ensures that check_appointment_availability is called with urgency routine and the booking reference")],
                         USER_AGENT: []},
              "advice": {AI_AGENT: [_criterion("Reads the earliest slot back in plain words and waits for the patient's yes before scheduling")],
                         USER_AGENT: []}}
    merged, dropped = merge_stages(stages, 30)
    assert len(merged[AI_AGENT]) == 2 and dropped == 0


def test_a_short_criterion_is_compared_by_wording_not_by_content():
    stages = {"record": {AI_AGENT: [_criterion("Greets her warmly")], USER_AGENT: []},
              "advice": {AI_AGENT: [_criterion("Greets her kindly")], USER_AGENT: []}}
    merged, dropped = merge_stages(stages, 30)
    assert len(merged[AI_AGENT]) == 2 and dropped == 0


def test_the_content_threshold_is_a_share_not_a_certainty():
    assert 0 < SHARED_CONTENT < 1


def test_the_manner_request_names_its_categories_and_forbids_the_other_stages_work():
    sentence = pass_sentence(MANNER, 30)
    assert all(f"`{name}`" in sentence for name in MANNER_CATEGORIES[AI_AGENT] | MANNER_CATEGORIES[USER_AGENT])
    assert "which tool is called" in sentence and "discarded" in sentence


def test_a_stage_other_than_manner_is_not_given_the_manner_wording():
    from segment_rubrics.counts import PHASES

    assert "discarded" not in pass_sentence(PHASES[0], 30)
