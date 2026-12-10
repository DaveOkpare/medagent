"""A segment's rubric is written by conversation stage, the standing library is adapted into it, and it is edited."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from jobs.segment_details.parse_batch_output import PARAGRAPH_LABELS
from prompts.segment_rubric_prompt import SEGMENT_RUBRIC_PROMPT
from schema.rubrics import RubricCriterion
from segment_rubrics import library
from segment_rubrics.batch_messages import custom_id, every_request, parse_custom_id, stage_of
from segment_rubrics.combine import ID_PREFIX, join, without_the_pruned
from segment_rubrics.counts import COUNTS, PASS_COUNTS, PHASE_CODES, PHASES, counts_sentence, pass_sentence
from segment_rubrics.validate import check_reply

SEGMENT = {"segment_id": "SEG-01", "expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "mandatory_tools": ["log_triage_outcome"],
           "estimated_turns": 30}
OUTCOME_LOGGED = ("Logs the outcome as ADMIN_TASK_COMPLETED with triage category admin through the triage tool once the "
                  "appointment is confirmed.")
OUTCOME_REWORDED = ("Ensures that the triage tool logs the outcome as ADMIN_TASK_COMPLETED with triage category admin, once "
                    "the appointment is successfully scheduled.")


def _c(text, weight=6, **extra):
    return {"id": "x", "title": "t", "category": "accuracy", "match_criteria": text, "weight": weight, **extra}


def _stage(name, ai=(), user=()):
    return {name: {"ai_agent": list(ai), "user_agent": list(user)}}


def _chunk(ai=(), user=()):
    return {"ai_agent": list(ai), "user_agent": list(user)}


# ==========================================================================
# THE STAGES
# ==========================================================================

def test_there_are_five_conversation_stages_and_manner_is_not_one_of_them():
    assert [phase.name for phase in PHASES] == ["opening", "history", "record", "advice", "close"]
    assert PHASE_CODES["manner"] == "M"


def test_a_stage_is_asked_for_what_only_it_writes_and_its_sizes():
    sentence = pass_sentence(PHASES[2])
    assert "record stage" in sentence and PHASES[2].owns in sentence
    assert "6 to 12" in sentence and "3 to 5" in sentence and "`when`" in sentence


def test_no_stage_is_told_turn_numbers():
    assert not any("turns" in pass_sentence(phase) for phase in PHASES)


def test_only_one_stage_is_told_to_write_the_tool_calls_and_only_one_the_logged_outcome():
    assert [phase.name for phase in PHASES if "every tool" in phase.owns] == ["record"]
    assert [phase.name for phase in PHASES if "outcome and triage category logged" in phase.owns] == ["close"]


def test_a_single_request_is_still_told_everything_to_cover():
    assert all(phase.owns in counts_sentence() for phase in PHASES)


def test_five_stages_together_reach_the_segments_floors():
    assert sum(PASS_COUNTS["ai_agent"][0] for _ in PHASES) >= COUNTS["ai_agent"][0]
    assert sum(PASS_COUNTS["user_agent"][0] for _ in PHASES) >= COUNTS["user_agent"][0]


def test_the_writer_is_told_one_direction_and_to_discriminate():
    assert "checked once, in one direction" in SEGMENT_RUBRIC_PROMPT
    assert "excellent assistant from an adequate one" in SEGMENT_RUBRIC_PROMPT


# ==========================================================================
# THE STANDING LIBRARY IN CHUNKS
# ==========================================================================

@pytest.mark.parametrize("side, name", [("ai_agent", "general_rubrics_ai_agent.json"),
                                        ("user_agent", "general_rubrics_user_agent.json")])
def test_every_standing_criterion_is_in_exactly_one_chunk(side, name):
    general = {"ai_agent": [], "user_agent": [], side: read(DATA_DIR / name)}
    offered = [one["id"] for chunk in library.CHUNKS
               for one in library.standing_for(chunk.name, general, {})[side]]
    assert sorted(offered) == sorted(one["id"] for one in general[side])


def test_the_theme_chunk_holds_both_sides_of_the_discussion_types_criteria():
    theme = {"ai_agent": [{"id": "A"}], "user_agent": [{"id": "U"}]}
    assert library.standing_for(library.THEME_CHUNK, {}, theme) == theme


def test_an_unknown_chunk_is_refused():
    with pytest.raises(ValueError, match="No library chunk"):
        library.standing_for("nope", {}, {})


def test_every_chunk_name_fits_the_apis_sixty_four_characters():
    from briefs.batches import as_the_api_names_it

    names = ["a-" + chunk for chunk in library.CHUNK_NAMES] + [phase.name for phase in PHASES] + ["edit"]
    assert all(len(as_the_api_names_it(custom_id("train", "PT000001", "S-045", "SEG-04", name))) <= 64
               for name in names)


# ==========================================================================
# JOINING
# ==========================================================================

def test_joined_criteria_carry_their_stage_and_a_fresh_id_with_the_stage_letter_and_no_turns():
    merged, dropped = join({**_stage("opening", [_c("Ensures that it greets with the patient's name")],
                                     [_c("Includes a typo", 5)]), **_stage("close", [_c("Ensures that it logs")])})
    assert dropped == 0
    assert [(one["id"], one["phase"]) for one in merged["ai_agent"]] == [("SG-AI-O001", "opening"), ("SG-AI-C002", "close")]
    assert merged["user_agent"][0]["id"] == "SG-UA-O001" and "turns" not in merged["ai_agent"][0]


def test_an_adapted_criterion_takes_the_stage_it_names_and_sorts_into_it():
    merged, _ = join(_stage("close", [_c("Ensures that it logs")]),
                     [_chunk([_c("Ensures that the mother is asked about the fall", phase="history")])])
    assert [one["phase"] for one in merged["ai_agent"]] == ["history", "close"]


@pytest.mark.parametrize("named", ["throughout", "", None, "manner"])
def test_an_adapted_criterion_naming_no_known_stage_holds_across_the_chat(named):
    merged, _ = join({}, [_chunk([_c("Ensures that words are plain", phase=named)])])
    assert merged["ai_agent"][0]["phase"] == "manner" and merged["ai_agent"][0]["id"] == "SG-AI-M001"


def test_an_adapted_criterion_that_repeats_a_stage_criterion_is_dropped_and_the_stage_wins():
    merged, dropped = join(_stage("advice", [_c(OUTCOME_LOGGED)]), [_chunk([_c(OUTCOME_REWORDED, phase="close")])])
    assert dropped == 1 and [one["phase"] for one in merged["ai_agent"]] == ["advice"]


def test_a_penalty_for_leaving_out_what_a_reward_asks_is_its_mirror():
    merged, dropped = join(_stage("history", [
        _c("Ensures that the assistant asks about bleeding, joint swelling and a new rash"),
        _c("Fails to include a question about bleeding, joint swelling or a new rash", -8)]))
    assert dropped == 1 and merged["ai_agent"][0]["weight"] > 0


def test_a_penalty_for_a_distinct_act_is_kept_beside_the_reward_about_the_same_thing():
    merged, dropped = join(_stage("advice", [
        _c("Ensures that the assistant tells the mother to bring the child in today for the swollen knee"),
        _c("Inappropriately includes reassurance that the swollen knee can wait for the next visit", -8)]))
    assert dropped == 0 and len(merged["ai_agent"]) == 2


def test_two_checks_that_share_a_tool_but_name_different_things_are_both_kept():
    merged, dropped = join(_stage("record", [
        _c("Ensures that check_appointment_availability is called with urgency routine and the booking reference"),
        _c("Ensures that the earliest slot is read back in plain words and the patient's yes awaited before booking")]))
    assert dropped == 0 and len(merged["ai_agent"]) == 2


def test_a_short_criterion_is_compared_by_wording_not_by_content():
    merged, dropped = join(_stage("record", [_c("Ensures that it greets her warmly"), _c("Describes her clinic")]))
    assert dropped == 0 and len(merged["ai_agent"]) == 2


def test_the_same_wording_on_the_two_sides_is_not_a_duplicate():
    merged, dropped = join(_stage("opening", [_c("Ensures that it opens well")], [_c("Ensures that it opens well")]))
    assert dropped == 0 and len(merged["ai_agent"]) == len(merged["user_agent"]) == 1


def test_nothing_written_joins_to_two_empty_lists():
    assert join({}) == ({"ai_agent": [], "user_agent": []}, 0)
    assert set(ID_PREFIX) == {"ai_agent", "user_agent"}


# ==========================================================================
# THE EDIT
# ==========================================================================

def _rubric():
    return join({**_stage("record", [_c("Ensures that log_triage_outcome is called with the urgent outcome", title="log"),
                                     _c("Ensures that the knee is examined for warmth and swelling")]),
                 **_stage("close", [_c("Documents the swollen knee in the patient state", category="patient_state"),
                                    _c("Includes the outcome named exactly", category="expected_outcome")])})[0]


def _ids(rubric):
    return [one["id"] for one in rubric["ai_agent"]]


def _drop(identifier, reason="duplicate", kept=""):
    return {"id": identifier, "reason": reason, "kept": kept}


def test_a_named_duplicate_is_removed_when_its_keeper_stays():
    rubric = _rubric()
    first, second = _ids(rubric)[:2]
    edited, removed = without_the_pruned(rubric, [_drop(second, "duplicate", first)], [])
    assert second not in _ids(edited) and removed == {"duplicate": 1}


@pytest.mark.parametrize("reason", ["duplicate", "mirror", "contained", "contradicts"])
def test_a_drop_that_needs_a_keeper_is_ignored_without_one(reason):
    rubric = _rubric()
    for kept in ("", "SG-AI-Z999", _ids(rubric)[1]):
        edited, removed = without_the_pruned(rubric, [_drop(_ids(rubric)[1], reason, kept)], [])
        assert _ids(edited) == _ids(rubric) and removed == {}


@pytest.mark.parametrize("reason", ["generic", "unjudgeable"])
def test_a_weak_criterion_needs_no_keeper(reason):
    rubric = _rubric()
    edited, removed = without_the_pruned(rubric, [_drop(_ids(rubric)[1], reason)], [])
    assert len(_ids(edited)) == len(_ids(rubric)) - 1 and removed == {reason: 1}


def test_two_criteria_cannot_each_be_dropped_in_favor_of_the_other():
    rubric = _rubric()
    first, second = _ids(rubric)[:2]
    edited, _ = without_the_pruned(rubric, [_drop(first, "duplicate", second), _drop(second, "duplicate", first)], [])
    assert second in _ids(edited) and first not in _ids(edited)


def test_a_criterion_standing_in_anothers_place_is_not_dropped_after_it():
    rubric = _rubric()
    first, second, third = _ids(rubric)[:3]
    edited, removed = without_the_pruned(rubric, [_drop(first, "duplicate", second),
                                                  _drop(second, "duplicate", third)], [])
    assert second in _ids(edited) and removed == {"duplicate": 1}


def test_an_editor_that_names_nearly_all_of_a_side_is_not_followed_there():
    rubric = _rubric()
    edited, removed = without_the_pruned(rubric, [_drop(one, "generic") for one in _ids(rubric)], [])
    assert _ids(edited) == _ids(rubric) and removed == {}


@pytest.mark.parametrize("position", [0, 2, 3])
def test_the_last_check_of_a_required_tool_the_state_or_the_outcome_is_never_removed(position):
    rubric = _rubric()
    guarded = _ids(rubric)[position]
    edited, removed = without_the_pruned(rubric, [_drop(guarded, "generic")], ["log_triage_outcome"])
    assert guarded in _ids(edited) and removed == {}


def test_an_unknown_id_or_reason_is_ignored():
    rubric = _rubric()
    edited, removed = without_the_pruned(
        rubric, [_drop("SG-AI-Z001", "generic"), _drop(_ids(rubric)[1], "boring")], [])
    assert edited == rubric and removed == {}


# ==========================================================================
# THE SCHEMA AND A STAGE'S REPLY
# ==========================================================================

def test_a_criterion_can_carry_its_stage_its_condition_and_the_standing_criterion_it_adapts():
    one = RubricCriterion.model_validate(_c("Ensures that it logs", phase="close", when="after the outcome is settled",
                                            source="GEN-AI-001"))
    assert (one.phase, one.source) == ("close", "GEN-AI-001")
    assert "turns" not in RubricCriterion.model_fields


def test_a_criterion_with_no_placement_is_still_valid_as_every_standing_criterion_is():
    assert RubricCriterion.model_validate(_c("Ensures that it logs")).phase is None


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
    assert not any("required tool" in note for note in stage.warnings)
    assert any("required tool" in note for note in whole.warnings)


# ==========================================================================
# THE REQUESTS
# ==========================================================================

def test_a_custom_id_can_carry_a_stage_and_the_cohort_patient_session_and_segment_still_parse():
    identifier = custom_id("eval", "EV000001", "S-045", "SEG-04", "record")
    assert identifier.endswith("::record") and stage_of(identifier) == "record"
    assert parse_custom_id(identifier) == ("eval", "EV000001", "S-045", "SEG-04")
    assert stage_of(custom_id("eval", "EV000001", "S-045", "SEG-04")) == ""


def test_every_stage_of_a_staged_segment_gets_its_own_request():
    whole = "\n\n".join(f"{label}: text" for label in PARAGRAPH_LABELS)
    requests = list(every_request(staged={"PT000001|S-001|SEG-01": whole}, phases=PHASES))
    assert [stage_of(one["custom_id"]) for one in requests] == [phase.name for phase in PHASES]
    users = [one["params"]["messages"][0]["content"] for one in requests]
    assert len(set(users)) == len(PHASES) and all("This stage alone writes" in user for user in users)
