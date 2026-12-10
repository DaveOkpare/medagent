"""The rubric run in rounds reads each round's replies, notes what it could not use, and resumes."""

import json

from segment_rubrics import pipeline
from segment_rubrics.batch_messages import Written
from segment_rubrics.pipeline import (
    ADAPTED_SCHEMA, EDIT_ROUNDS, Round, _request, adapted_chunks, edited, joined_rounds, merged, run_round, stage_rubrics,
)

ADDRESS = "PT000001|S-001|SEG-01"
SEGMENT = {"segment_id": "SEG-01", "mandatory_tools": ["log_triage_outcome"]}
SEGMENTS = {ADDRESS: Written("train", "PT000001", SEGMENT, {"session_id": "S-001"})}


def criterion(text, weight=5, **more):
    return {"id": "x", "title": "t", "category": "accuracy", "match_criteria": text, "weight": weight, **more}


def line(stage, reply, status=200):
    identifier = SEGMENTS[ADDRESS].custom_id(stage).replace("::", "__")
    body = {"choices": [{"message": {"content": json.dumps(reply)}}]}
    return {"custom_id": identifier, "response": {"status_code": status, "body": body}}


def test_a_stages_criteria_are_kept_and_the_missing_stages_are_noted():
    reply = {"ai_agent": [criterion("Ensures that it asks about fever")],
             "user_agent": [criterion("Ensures that the patient writes briefly")]}
    rubrics, notes = stage_rubrics([line("history", reply)], SEGMENTS)
    assert rubrics[ADDRESS]["ai_agent"][0]["match_criteria"] == "Ensures that it asks about fever"
    assert "no usable reply for the close stage" in notes[ADDRESS]


def test_a_failed_reply_is_noted_and_yields_no_rubric():
    rubrics, notes = stage_rubrics([line("history", {}, status=500)], SEGMENTS)
    assert rubrics == {} and "status 500" in notes[ADDRESS][0]


def test_adapted_chunks_come_back_in_the_librarys_order():
    def reply(text):
        return {"ai_agent": [criterion(text, source="G-1", phase="manner")], "user_agent": []}

    chunks, _notes = adapted_chunks([line("a-manner", reply("Ensures that it is gentle")),
                                     line("a-safety", reply("Ensures that it names the warning sign"))])
    assert [one["ai_agent"][0]["match_criteria"] for one in chunks[ADDRESS]] == [
        "Ensures that it names the warning sign", "Ensures that it is gentle"]


def test_joining_the_rounds_keeps_a_stages_criterion_over_its_adapted_repeat():
    written = {ADDRESS: {"ai_agent": [criterion("Ensures that it asks about fever", phase="history")],
                         "user_agent": []}}
    chunks = {ADDRESS: [{"ai_agent": [criterion("Ensures that it asks about fever", phase="manner")],
                         "user_agent": []}]}
    joined, notes = joined_rounds(written, chunks)
    assert [one["phase"] for one in joined[ADDRESS]["ai_agent"]] == ["history"]
    assert notes[ADDRESS] == ["dropped 1 repeats on joining"]


def test_a_segment_the_editor_did_not_answer_is_left_as_it_was():
    joined = {ADDRESS: {"ai_agent": [criterion("Ensures that it asks about fever")], "user_agent": []}}
    assert edited([line("edit", {}, status=500)], SEGMENTS, joined)[0] == joined


def test_notes_from_several_rounds_are_kept_in_order():
    assert merged({"a": ["one"]}, {"a": ["two"], "b": ["three"]}) == {"a": ["one", "two"], "b": ["three"]}


def test_a_request_carries_its_schema_and_both_halves_of_the_prompt():
    params = _request("id", ("SYSTEM", "USER"), ADAPTED_SCHEMA)["params"]
    assert params["system"][0]["text"] == "SYSTEM" and params["messages"][0]["content"] == "USER"
    assert params["output_config"]["format"]["schema"] is ADAPTED_SCHEMA


def test_a_finished_round_is_read_back_without_calling_anything(tmp_path):
    (tmp_path / "output.jsonl").write_text(json.dumps({"custom_id": "kept"}) + "\n", encoding="utf-8")
    assert run_round(None, Round(tmp_path, "model", ""), []) == [{"custom_id": "kept"}]


def test_the_second_editing_round_reads_what_the_first_left(tmp_path, monkeypatch):
    shown = []
    kept = {"ai_agent": [criterion("Ensures that it asks about fever", phase="history"),
                         criterion("Ensures that it asks about a temperature", phase="advice")], "user_agent": []}
    kept = {"ai_agent": [{**one, "id": f"SG-AI-{number}"} for number, one in enumerate(kept["ai_agent"])],
            "user_agent": []}

    def reply_to(_client, this_round, requests):
        if this_round.directory.name in EDIT_ROUNDS:
            shown.append(len(requests[0]))
            return [line("edit", {"drop": [{"id": "SG-AI-1", "reason": "generic", "kept": ""}]})]
        return []

    monkeypatch.setattr(pipeline, "segments_to_write", lambda staged: list(SEGMENTS.values()))
    monkeypatch.setattr(pipeline, "connect", lambda: None)
    monkeypatch.setattr(pipeline, "every_request", lambda **_: [])
    monkeypatch.setattr(pipeline, "adaptation_requests", lambda *_: [])
    monkeypatch.setattr(pipeline, "joined_rounds", lambda *_: ({ADDRESS: kept}, {}))
    monkeypatch.setattr(pipeline, "edit_requests", lambda _segments, joined: [joined[ADDRESS]["ai_agent"]])
    monkeypatch.setattr(pipeline, "run_round", reply_to)
    monkeypatch.setattr(pipeline, "store", lambda *_: {})
    monkeypatch.setattr(pipeline, "report_spend", lambda *_: None)
    pipeline.run(pipeline.Plan(tmp_path, "model", "editor", ""), None)
    assert shown == [2, 1]
