"""The deterministic verdicts and scores, on inline turns and criteria."""

import pytest
from review_export.verdicts import (
    MAX_VERDICTS_PER_TURN,
    applicable_turn_indices,
    criteria_per_turn,
    degraded_below,
    is_met,
    score_of,
    turn_views,
    verdict_of,
    verdicts_for,
)


def criterion(identifier="X", weight=5, phase="manner", category="communication_quality", text="") -> dict:
    return {"id": identifier, "title": f"Title {identifier}", "category": category,
            "match_criteria": text, "weight": weight, "phase": phase}


def dialogue(pairs: int, tool_turns: tuple[int, ...] = ()) -> list[dict]:
    turns = []
    for number in range(pairs):
        turns.append({"role": "user", "content": f"u{number}"})
        calls = [{"name": "fetch_patient_profile"}] if number in tool_turns else []
        turns.append({"role": "assistant", "content": f"a{number}", "tool_calls": calls})
    return turns


def indices(phase: str, side: str, turns: list[dict]) -> list[int]:
    return applicable_turn_indices(criterion(phase=phase), side, turn_views(turns))


def test_opening_selects_the_first_two_turns_of_the_side():
    assert indices("opening", "ai_agent", dialogue(5)) == [1, 3]


def test_close_selects_the_last_two_turns_of_the_side():
    assert indices("close", "user_agent", dialogue(5)) == [6, 8]


def test_history_selects_the_ten_to_sixty_percent_span():
    assert indices("history", "ai_agent", dialogue(10)) == [3, 5, 7, 9, 11]


def test_advice_selects_the_forty_to_ninety_percent_span():
    assert indices("advice", "ai_agent", dialogue(10)) == [9, 11, 13, 15, 17]


def test_record_selects_assistant_turns_with_tool_calls():
    assert indices("record", "ai_agent", dialogue(4, tool_turns=(1, 3))) == [3, 7]


def test_record_never_selects_a_user_turn():
    assert indices("record", "user_agent", dialogue(4, tool_turns=(1,))) == []


def test_manner_selects_every_turn_of_the_side():
    assert indices("manner", "user_agent", dialogue(3)) == [0, 2, 4]


def test_an_unknown_phase_selects_nothing():
    assert indices("whenever", "ai_agent", dialogue(3)) == []


def test_a_one_turn_side_is_both_opening_and_close():
    turns = dialogue(1)
    assert indices("opening", "ai_agent", turns) == indices("close", "ai_agent", turns) == [1]


def test_a_tool_use_criterion_applies_only_to_turns_with_tool_calls():
    tool_use = criterion(category="tool_use")
    views = turn_views(dialogue(4, tool_turns=(2,)))
    assert applicable_turn_indices(tool_use, "ai_agent", views) == [5]


def test_a_tool_use_criterion_prefers_the_turns_whose_tool_it_names():
    turns = dialogue(3, tool_turns=(0,))
    turns[3]["tool_calls"] = [{"name": "update_user_data"}]
    tool_use = criterion(category="tool_use", text="calls update_user_data afterwards")
    assert applicable_turn_indices(tool_use, "ai_agent", turn_views(turns)) == [3]


def test_a_tool_use_criterion_on_a_dialogue_without_tool_calls_applies_nowhere():
    assert applicable_turn_indices(criterion(category="tool_use"), "ai_agent", turn_views(dialogue(3))) == []


def test_each_turn_is_tested_only_by_the_criteria_of_its_side():
    rubric = {"ai_agent": [criterion("A")], "user_agent": [criterion("U")]}
    per_turn = criteria_per_turn(rubric, turn_views(dialogue(1)))
    assert [[item["id"] for item in criteria] for criteria in per_turn] == [["U"], ["A"]]


def test_a_turn_keeps_at_most_twelve_criteria_the_heaviest_first():
    rubric = {"ai_agent": [criterion(f"C{number:02d}", weight=number + 1) for number in range(20)]}
    kept = criteria_per_turn(rubric, turn_views(dialogue(1)))[1]
    assert len(kept) == MAX_VERDICTS_PER_TURN
    assert kept[0]["weight"] == 20


def test_a_heavy_penalty_outranks_a_light_reward_in_the_cap():
    rubric = {"ai_agent": [criterion(f"C{number:02d}", weight=1) for number in range(12)]
              + [criterion("PENALTY", weight=-9)]}
    kept = criteria_per_turn(rubric, turn_views(dialogue(1)))[1]
    assert kept[0]["id"] == "PENALTY"


def test_the_same_criterion_and_turn_always_decide_the_same():
    assert [is_met(criterion("Q"), "7") for _ in range(3)] == [is_met(criterion("Q"), "7")] * 3


def test_verdicts_are_identical_across_two_runs():
    criteria = [criterion(f"C{number}", weight=number + 1) for number in range(8)]
    assert verdicts_for(criteria, "4") == verdicts_for(criteria, "4")


def test_about_four_fifths_of_rewards_are_met():
    met = sum(is_met(criterion(f"C{number}", weight=3), "1") for number in range(1000))
    assert 740 <= met <= 860


def test_about_a_tenth_of_penalties_are_met():
    met = sum(is_met(criterion(f"C{number}", weight=-3), "1") for number in range(1000))
    assert 50 <= met <= 150


def test_a_verdict_reason_is_built_from_the_title():
    assert verdict_of(criterion("A"), True)["reason"] == "Shown: Title A."
    assert verdict_of(criterion("A"), False)["reason"] == "Not shown: Title A."


def test_a_verdict_has_the_contract_keys():
    assert list(verdict_of(criterion("A"), True)) == ["criterion_id", "met", "weight", "reason"]


def test_the_score_is_met_weight_over_positive_weight():
    verdicts = [{"met": True, "weight": 6}, {"met": False, "weight": 2}]
    assert score_of(verdicts) == 0.75


def test_a_met_penalty_lowers_the_score():
    verdicts = [{"met": True, "weight": 8}, {"met": True, "weight": -4}]
    assert score_of(verdicts) == 0.5


def test_the_score_never_drops_below_zero():
    assert score_of([{"met": False, "weight": 2}, {"met": True, "weight": -9}]) == 0.0


def test_a_turn_with_no_positive_criterion_has_a_null_score():
    assert score_of([{"met": True, "weight": -3}]) is None
    assert score_of([]) is None


def test_degrading_gets_the_score_under_the_ceiling():
    criteria = [criterion("A", weight=6), criterion("B", weight=4)]
    verdicts = [verdict_of(item, True) for item in criteria]
    assert score_of(degraded_below(criteria, verdicts, 0.5)) < 0.5


def test_degrading_without_a_ceiling_changes_nothing():
    verdicts = [verdict_of(criterion("A"), True)]
    assert degraded_below([criterion("A")], verdicts, None) == verdicts


@pytest.mark.parametrize("ceiling", [0.0, 0.3])
def test_degrading_stops_when_no_reward_is_left_to_withdraw(ceiling):
    criteria = [criterion("A", weight=6)]
    result = degraded_below(criteria, [verdict_of(criteria[0], True)], ceiling)
    assert result[0]["met"] is False
