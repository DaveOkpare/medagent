"""Conversation-record fixtures built from an inline dialogue and an inline bundle session."""

import pytest
from review_export.records import (
    ASSISTANT_THRESHOLD,
    built_record,
    dialogues_for_session,
    missing_dialogue_keys,
    record_filename,
)
from review_export.verdicts import verdicts_for

RECORD_KEYS = ["schema_version", "seed_id", "patient_id", "session_id", "run", "segments", "turns", "recorded"]
TURN_KEYS = ["index", "role", "segment_id", "content", "attachments", "score", "accepted", "end_tag",
             "rubric_verdicts", "judge_feedback", "attempts", "kept_attempt"]
CRITERIA = [
    {"id": "SEG-01:A1", "title": "Greets", "category": "communication_quality", "match_criteria": "greets",
     "weight": 6, "phase": "opening", "when": "", "source": None, "origin": "segment"},
    {"id": "SEG-01:T1", "title": "Reads profile", "category": "tool_use", "match_criteria": "fetch_patient_profile",
     "weight": 5, "phase": "manner", "when": "", "source": None, "origin": "segment"},
    {"id": "SEG-01:P1", "title": "Blames", "category": "safety", "match_criteria": "blames", "weight": -4,
     "phase": "manner", "when": "", "source": None, "origin": "segment"},
]
SESSION = {"session_id": "S-1", "segments": [{
    "segment_id": "SEG-01", "brief": "SETTING: x", "expected_outcome": "SELF_CARE", "discussion_type": "d",
    "attack_type": "None", "linked_emr_event_indices": [3],
    "photos": [{"filename": "a.jpg", "description": "arm", "analysis": "red"}],
    "rubric": {"ai_agent": CRITERIA, "user_agent": [CRITERIA[0]]}}]}
TOOL_CALL = {"name": "fetch_patient_profile", "arguments": {}, "result": {},
             "documents": [{"kind": "profile", "ref": "PT1", "label": "Profile"}]}
DIALOGUE = {"turns": [
    {"role": "user", "content": "hello", "attachments": [{"filename": "a.jpg", "description": "arm",
                                                          "attachment_id": "ATT-1"}]},
    {"role": "assistant", "content": "hi", "tool_calls": [TOOL_CALL]},
    {"role": "user", "content": "bye", "end_tag": True},
]}


def record(dialogue: dict = DIALOGUE) -> dict:
    return built_record("PT1", SESSION, {"SEG-01": dialogue})


def test_a_record_has_the_contract_keys():
    assert list(record()) == RECORD_KEYS


def test_the_record_names_its_seed_patient_and_session():
    built = record()
    assert (built["seed_id"], built["patient_id"], built["session_id"], built["recorded"]) == (
        "PT1/S-1", "PT1", "S-1", {})


def test_the_run_is_marked_as_a_fixture_with_sample_models():
    run = record()["run"]
    assert run["run_id"] == "FIXTURE"
    assert set(run["models"].values()) == {"sample-fixture"}
    assert run["thresholds"] == {"user": 0.7, "assistant": 0.75, "max_attempts": 3}
    assert (run["status"], run["end_reason"]) == ("completed", "user_end_tag")


def test_the_segment_carries_the_bundle_fields_and_its_turn_span():
    segment = record()["segments"][0]
    assert segment["brief"] == "SETTING: x"
    assert segment["linked_emr_event_indices"] == [3]
    assert (segment["first_turn"], segment["last_turn"]) == (0, 2)
    assert segment["rubric"]["ai_agent"] == CRITERIA


def test_a_record_photo_holds_only_filename_and_description():
    assert record()["segments"][0]["photos"] == [{"filename": "a.jpg", "description": "arm"}]


def test_an_assistant_turn_has_the_contract_keys_with_tool_calls():
    turn = record()["turns"][1]
    assert list(turn) == TURN_KEYS[:5] + ["tool_calls"] + TURN_KEYS[5:]


def test_a_user_turn_has_no_tool_calls_key():
    assert list(record()["turns"][0]) == TURN_KEYS


def test_a_turn_keeps_its_attachments_and_end_tag():
    turns = record()["turns"]
    assert turns[0]["attachments"][0]["attachment_id"] == "ATT-1"
    assert (turns[0]["end_tag"], turns[2]["end_tag"]) == (False, True)


def test_the_kept_turn_is_accepted():
    assert all(turn["accepted"] for turn in record()["turns"])


def test_a_tool_use_verdict_appears_only_on_the_assistant_turn_with_a_call():
    turns = record()["turns"]
    has_tool_verdict = [any(v["criterion_id"] == "SEG-01:T1" for v in turn["rubric_verdicts"]) for turn in turns]
    assert has_tool_verdict == [False, True, False]


def test_a_turn_holds_only_the_verdicts_of_criteria_that_applied():
    ids = [verdict["criterion_id"] for verdict in record()["turns"][0]["rubric_verdicts"]]
    assert ids == ["SEG-01:A1"]


def test_the_record_is_identical_across_two_builds():
    assert record() == record()


def test_a_turn_score_is_computed_from_its_verdicts():
    turn = record()["turns"][1]
    met = sum(v["weight"] for v in turn["rubric_verdicts"] if v["met"])
    possible = sum(v["weight"] for v in turn["rubric_verdicts"] if v["weight"] > 0)
    assert turn["score"] == round(min(max(met / possible, 0), 1), 2)


def test_a_turn_with_no_positive_criterion_is_unscored_and_accepted():
    session = {"session_id": "S-1", "segments": [{**SESSION["segments"][0], "rubric": None}]}
    built = built_record("PT1", session, {"SEG-01": DIALOGUE})
    assert (built["turns"][0]["score"], built["turns"][0]["accepted"]) == (None, True)


def test_the_kept_attempt_points_at_the_last_draft():
    turn = record(rejected_dialogue())["turns"][1]
    assert turn["kept_attempt"] == len(turn["attempts"]) - 1
    assert turn["attempts"][turn["kept_attempt"]]["content"] == turn["content"]


def test_a_turn_without_rejected_drafts_has_one_kept_attempt_and_no_feedback():
    turn = record()["turns"][0]
    assert [attempt["accepted"] for attempt in turn["attempts"]] == [True]
    assert turn["judge_feedback"] == ""


def rejected_dialogue() -> dict:
    turns = [dict(turn) for turn in DIALOGUE["turns"]]
    turns[1]["attempts"] = [{"content": "draft 1", "feedback": "too curt"},
                            {"content": "draft 2", "feedback": "no greeting"}]
    return {"turns": turns}


def test_rejected_drafts_come_first_and_the_kept_turn_last():
    attempts = record(rejected_dialogue())["turns"][1]["attempts"]
    assert [(a["content"], a["accepted"]) for a in attempts] == [("draft 1", False), ("draft 2", False), ("hi", True)]


def test_a_rejected_draft_keeps_its_feedback_and_verdicts():
    attempt = record(rejected_dialogue())["turns"][1]["attempts"][0]
    assert attempt["feedback"] == "too curt"
    assert attempt["rubric_verdicts"]


def test_a_rejected_draft_scores_no_higher_than_the_kept_turn_or_the_threshold():
    turn = record(rejected_dialogue())["turns"][1]
    ceiling = min(turn["score"], ASSISTANT_THRESHOLD)
    assert all(attempt["score"] <= ceiling for attempt in turn["attempts"][:-1])


def test_a_rejected_draft_scores_strictly_under_a_kept_turn_that_scored_something():
    many = [{**CRITERIA[0], "id": f"SEG-01:M{number}", "weight": 2 + number % 3, "phase": "manner"}
            for number in range(10)]
    session = {"session_id": "S-1", "segments": [{**SESSION["segments"][0], "rubric": {"ai_agent": many,
                                                                                      "user_agent": []}}]}
    built = built_record("PT1", session, {"SEG-01": rejected_dialogue()})
    turn = built["turns"][1]
    assert turn["score"] > 0
    assert all(attempt["score"] < min(turn["score"], ASSISTANT_THRESHOLD) for attempt in turn["attempts"][:-1])


def test_judge_feedback_is_the_last_rejected_drafts_feedback():
    assert record(rejected_dialogue())["turns"][1]["judge_feedback"] == "no greeting"


def test_the_scripts_judge_feedback_is_kept_when_there_are_no_drafts():
    turns = [dict(turn) for turn in DIALOGUE["turns"]]
    turns[0]["judge_feedback"] = "ok"
    assert record({"turns": turns})["turns"][0]["judge_feedback"] == "ok"


def test_a_session_with_no_dialogue_has_no_record():
    assert built_record("PT1", SESSION, {}) is None
    assert built_record("PT1", SESSION, {"SEG-01": {"turns": []}}) is None


def test_the_dialogues_of_one_session_are_picked_by_segment_id():
    script = {"PT1|S-1|SEG-01": DIALOGUE, "PT1|S-2|SEG-01": DIALOGUE, "PT2|S-1|SEG-01": DIALOGUE}
    assert list(dialogues_for_session(script, "PT1", "S-1")) == ["SEG-01"]


def test_a_rubric_segment_without_turns_is_reported_missing():
    keys = ["PT1|S-1|SEG-01", "PT1|S-1|SEG-02", "PT1|S-1|SEG-03"]
    script = {"PT1|S-1|SEG-01": DIALOGUE, "PT1|S-1|SEG-02": {"turns": []}}
    assert missing_dialogue_keys(keys, script) == ["PT1|S-1|SEG-02", "PT1|S-1|SEG-03"]


def test_a_record_is_filed_under_patient_and_session():
    assert record_filename("PT000004", "S-034") == "PT000004_S-034.json"


@pytest.mark.parametrize("count", [1, 2])
def test_turn_indices_run_on_across_segments(count):
    second = {**SESSION["segments"][0], "segment_id": "SEG-02"}
    session = {"session_id": "S-1", "segments": [SESSION["segments"][0], second][:count]}
    script = {"SEG-01": DIALOGUE, "SEG-02": DIALOGUE}
    built = built_record("PT1", session, script)
    assert [turn["index"] for turn in built["turns"]] == list(range(3 * count))
    assert built["segments"][-1]["last_turn"] == 3 * count - 1


def test_verdicts_on_a_draft_use_the_same_criteria_as_the_kept_turn():
    turn = record(rejected_dialogue())["turns"][1]
    kept_ids = [v["criterion_id"] for v in turn["rubric_verdicts"]]
    assert [v["criterion_id"] for v in turn["attempts"][0]["rubric_verdicts"]] == kept_ids
    assert verdicts_for(CRITERIA[:1], "0")[0]["criterion_id"] == "SEG-01:A1"
