"""A segment's rubric is written one stage of its conversation at a time and joined, each criterion placed on its turns."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobs.segment_details.parse_batch_output import PARAGRAPH_LABELS
from schema.rubrics import RubricCriterion
from segment_rubrics.batch_messages import custom_id, every_request, parse_custom_id, stage_of
from segment_rubrics.combine import NEAR_DUPLICATE, ID_PREFIX, merge_stages
from segment_rubrics.counts import COUNTS, MANNER, PASS_COUNTS, PHASES, STAGES, pass_sentence, turn_window
from segment_rubrics.doubleword import the_tag_of
from segment_rubrics.validate import check_reply

SEGMENT = {"segment_id": "SEG-01", "expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "mandatory_tools": ["log_triage_outcome"],
           "estimated_turns": 30}


def _c(text, weight=6, **extra):
    return {"id": "x", "title": "t", "category": "accuracy", "match_criteria": text, "weight": weight, **extra}


# ==========================================================================
# THE STAGES AND THEIR TURNS
# ==========================================================================

def test_there_are_five_stages_that_run_from_the_start_to_the_end_in_order():
    assert [phase.name for phase in PHASES] == ["opening", "history", "record", "advice", "close"]
    assert PHASES[0].starts == 0.0 and PHASES[-1].ends == 1.0
    assert [phase.starts for phase in PHASES] == sorted(phase.starts for phase in PHASES)


def test_every_stage_overlaps_its_neighbour_because_a_conversation_does_not_change_stage_on_a_turn():
    for before, after in zip(PHASES, PHASES[1:]):
        assert after.starts < before.ends


def test_a_stage_spans_whole_turns_of_a_segment_of_the_length_given():
    assert turn_window(PHASES[0], 30) == (1, 6) and turn_window(PHASES[-1], 30) == (25, 30)


@pytest.mark.parametrize("turns", [1, 2, 5, 12, 100])
def test_a_stage_always_spans_at_least_one_turn_inside_the_segment(turns):
    for phase in PHASES:
        first, last = turn_window(phase, turns)
        assert 1 <= first <= last <= max(turns, 1)


def test_a_stage_is_asked_for_its_own_turns_and_sizes_and_a_when():
    sentence = pass_sentence(PHASES[2], 30)
    assert "record stage" in sentence and "turns 8 to 22 of about 30" in sentence
    assert "8 to 30" in sentence and "4 to 12" in sentence and "`when`" in sentence
    assert "whose `when` falls in another stage is that stage's, not yours" in sentence


def test_five_stages_together_reach_the_segments_floors():
    assert sum(PASS_COUNTS["ai_agent"][0] for _ in PHASES) >= COUNTS["ai_agent"][0]
    assert sum(PASS_COUNTS["user_agent"][0] for _ in PHASES) >= COUNTS["user_agent"][0]


# ==========================================================================
# JOINING THE STAGES
# ==========================================================================

def _stages(**by_name):
    return {name: {"ai_agent": [_c(text) for text in texts[0]], "user_agent": [_c(text, 5) for text in texts[1]]}
            for name, texts in by_name.items()}


def test_joined_criteria_carry_their_stage_their_turns_and_a_fresh_id_with_the_stage_letter():
    merged, dropped = merge_stages(_stages(opening=(["Ensures that it greets with the patient's name"], ["Includes a typo"]),
                                           close=(["Ensures that it logs the outcome"], [])), 30)
    first, last = merged["ai_agent"]
    assert (first["id"], first["phase"], first["turns"]) == ("SG-AI-O001", "opening", [1, 6])
    assert (last["id"], last["phase"], last["turns"]) == ("SG-AI-C002", "close", [25, 30])
    assert merged["user_agent"][0]["id"] == "SG-UA-O001" and dropped == 0


def test_stages_are_joined_in_the_order_of_the_conversation_whatever_order_they_came_back_in():
    merged, _ = merge_stages(_stages(close=(["Ensures that it closes"], []), opening=(["Ensures that it opens"], [])), 30)
    assert [one["phase"] for one in merged["ai_agent"]] == ["opening", "close"]


def test_a_near_duplicate_across_stages_is_dropped_and_the_first_written_wins():
    merged, dropped = merge_stages(_stages(
        opening=(["Ensures that verify_patient_identity is called before any record detail is read back"], []),
        record=(["Ensures that verify_patient_identity is called before any record detail is read back."], [])), 30)
    assert dropped == 1 and [one["phase"] for one in merged["ai_agent"]] == ["opening"]


def test_two_criteria_about_different_things_are_both_kept():
    merged, dropped = merge_stages(_stages(
        opening=(["Ensures that the assistant asks who is typing"], []),
        history=(["Ensures that the assistant asks about floodwater exposure"], [])), 30)
    assert dropped == 0 and len(merged["ai_agent"]) == 2 and 0 < NEAR_DUPLICATE < 1


def test_the_same_wording_on_the_two_sides_is_not_a_duplicate():
    merged, dropped = merge_stages(_stages(opening=(["Ensures that it opens well"], ["Ensures that it opens well"])), 30)
    assert dropped == 0 and len(merged["ai_agent"]) == len(merged["user_agent"]) == 1


def test_a_stage_that_gave_nothing_is_simply_absent():
    merged, _ = merge_stages({}, 30)
    assert merged == {"ai_agent": [], "user_agent": []}


def test_ids_run_on_within_a_side_across_stages():
    merged, _ = merge_stages(_stages(opening=(["Ensures that the assistant asks who is typing", "Ensures that verify_patient_identity runs first"], []),
                                     history=(["Ensures that something else entirely"], [])), 30)
    assert [one["id"] for one in merged["ai_agent"]] == ["SG-AI-O001", "SG-AI-O002", "SG-AI-H003"]
    assert set(ID_PREFIX) == {"ai_agent", "user_agent"}


def test_a_criterion_can_carry_its_placement_and_still_validate_as_a_rubric_criterion():
    one = RubricCriterion.model_validate(_c("Ensures that it logs", phase="close", turns=[25, 30], when="after the outcome is settled"))
    assert one.turns == (25, 30) and one.phase == "close" and one.when == "after the outcome is settled"


def test_a_criterion_with_no_placement_is_still_valid_as_every_standing_criterion_is():
    assert RubricCriterion.model_validate(_c("Ensures that it logs")).phase is None


# ==========================================================================
# CHECKING A STAGE'S REPLY
# ==========================================================================

def _reply(ai, user):
    return {"ai_agent": [_c(f"Ensures that item {n} of the stage", 5, id=f"SG-AI-{n:02d}") for n in range(ai)],
            "user_agent": [_c(f"Includes behaviour {n} of the patient", 5, id=f"SG-UA-{n:02d}") for n in range(user)]}


def test_a_stage_is_held_to_its_own_sizes_and_not_to_the_whole_segments():
    checked = check_reply(_reply(10, 5), SEGMENT, "S-001", PASS_COUNTS, whole_segment=False)
    assert not any("holds" in note for note in checked.warnings)
    assert any("ai_agent holds 10" in note for note in check_reply(_reply(10, 5), SEGMENT, "S-001").warnings)


def test_a_stage_is_not_asked_to_cover_every_tool_the_outcome_and_the_patient_state():
    stage = check_reply(_reply(10, 5), SEGMENT, "S-001", PASS_COUNTS, whole_segment=False)
    whole = check_reply(_reply(10, 5), SEGMENT, "S-001")
    assert not any("required tool" in note for note in stage.warnings) and any("required tool" in note for note in whole.warnings)


def test_ids_with_a_stage_letter_are_in_the_house_form():
    reply = _reply(3, 3)
    reply["ai_agent"][0]["id"] = "SG-AI-H012"
    assert not any("not in the form" in note for note in check_reply(reply, SEGMENT, "S-001", PASS_COUNTS, False).warnings)


# ==========================================================================
# THE REQUESTS
# ==========================================================================

def test_a_custom_id_can_carry_a_stage_and_the_cohort_patient_session_and_segment_still_parse():
    identifier = custom_id("eval", "EV000001", "S-045", "SEG-04", "record")
    assert identifier.endswith("::record") and stage_of(identifier) == "record"
    assert parse_custom_id(identifier) == ("eval", "EV000001", "S-045", "SEG-04")
    assert stage_of(custom_id("eval", "EV000001", "S-045", "SEG-04")) == ""


def test_the_longest_stage_id_fits_the_apis_sixty_four_characters():
    from briefs.batches import as_the_api_names_it

    assert all(len(as_the_api_names_it(custom_id("eval", "EV000001", "S-045", "SEG-04", p.name))) <= 64 for p in PHASES)


def test_every_stage_of_a_staged_segment_gets_its_own_request_with_its_own_turns():
    six = "\n\n".join(f"{label}: text" for label in PARAGRAPH_LABELS)
    requests = list(every_request(staged={"PT000001|S-001|SEG-01": six}, phases=PHASES))
    assert [stage_of(one["custom_id"]) for one in requests] == [phase.name for phase in PHASES]
    users = [one["params"]["messages"][0]["content"] for one in requests]
    assert len(set(users)) == len(PHASES) and all("stage: about turns" in user for user in users)


def test_a_run_by_stages_is_stored_apart_from_a_whole_segment_run():
    model = "deepseek-ai/DeepSeek-V4-Flash-0731"
    assert the_tag_of(model, "sample", "none", True) == "deepseek-v4-flash-0731_sample_think-none_stages"
    assert the_tag_of(model, "sample", "none", False) == "deepseek-v4-flash-0731_sample_think-none"


# ==========================================================================
# THE MANNER STAGE
# ==========================================================================

def test_a_sixth_stage_covers_the_manner_across_the_whole_conversation():
    assert STAGES == PHASES + (MANNER,) and MANNER.name == "manner" and (MANNER.starts, MANNER.ends) == (0.0, 1.0)
    assert turn_window(MANNER, 30) == (1, 30)


def test_the_manner_stage_is_asked_for_plain_language_empathy_culture_and_the_patients_consistency():
    sentence = pass_sentence(MANNER, 30)
    for covered in ("plain words suited to this patient's literacy", "empathy", "beliefs, culture and means", "no jargon"):
        assert covered in sentence


def test_manner_criteria_are_joined_last_with_their_own_stage_letter_and_the_whole_segments_turns():
    merged, _ = merge_stages({"opening": {"ai_agent": [_c("Ensures that the assistant asks who is typing")], "user_agent": []},
                              "manner": {"ai_agent": [_c("Ensures that explanations use plain words for a low-literacy mother",
                                                                    category="communication_literacy")],
                                         "user_agent": []}}, 30)
    last = merged["ai_agent"][-1]
    assert (last["id"], last["phase"], last["turns"]) == ("SG-AI-M002", "manner", [1, 30])


def test_a_manner_criterion_that_repeats_a_conversation_stage_criterion_is_dropped():
    same = "Ensures that the assistant explains the result in plain words a low-literacy mother can follow"
    merged, dropped = merge_stages({"advice": {"ai_agent": [_c(same)], "user_agent": []},
                                    "manner": {"ai_agent": [_c(same + ".", category="communication_literacy")],
                                               "user_agent": []}}, 30)
    assert dropped == 1 and [one["phase"] for one in merged["ai_agent"]] == ["advice"]


def test_a_staged_segment_gets_six_requests_including_the_manner_one():
    six = "\n\n".join(f"{label}: text" for label in PARAGRAPH_LABELS)
    requests = list(every_request(staged={"PT000001|S-001|SEG-01": six}, phases=STAGES))
    assert [stage_of(one["custom_id"]) for one in requests][-1] == "manner" and len(requests) == 6
