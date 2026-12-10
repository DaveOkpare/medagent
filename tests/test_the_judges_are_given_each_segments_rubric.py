"""A segment's own rubric reaches its judges and the scorer, and nobody else.

Covers `data.segment_stores`, the task file `clinical.build_tasks` writes, the context
`agentinstruct.runner.Runner` hands each judge and how `clinical.score` counts the verdicts.
"""

import json

import pytest

from agentinstruct.runner import Runner
from agentinstruct.task import RUBRIC_HEADING, Segment, Task
from clinical.build_tasks import Generated, agent_judge_prompt, session_segments
from clinical.report import result_of
from clinical.score import (
    Side, criteria_of_segment, criteria_of_session, score_segments, segment_rubrics_of, session_of)
from clinical.task import SEGMENT_RUBRICS, rubric_for_judge, segment_from
from data import segment_stores
from prompts.ai_judge_agent_prompt import AI_JUDGE_AGENT_SYSTEM_PROMPT, SEGMENT_RUBRIC_RULE
from prompts.user_judge_agent_prompt import USER_JUDGE_AGENT_SYSTEM_PROMPT
from schema.rubrics import RubricCriterion

SEED_ID = "PT000001/S-005"
SESSION = session_of(SEED_ID)
FIRST = SESSION["segments"][0]
STANDING = "GEN-AI-001"
OWN = "SG-AI-O001"
NAMED = f"{FIRST['segment_id']}:{OWN}"


def a_criterion(identifier: str = OWN, source: str | None = STANDING, weight: int = 6) -> dict:
    return {"id": identifier, "title": "A title", "category": "tool_use", "weight": weight, "phase": "opening",
            "when": "", "source": source,
            "match_criteria": f"{'Ensures that' if weight > 0 else 'Inappropriately includes'} the thing is done."}


def a_store(**criterion) -> dict:
    address = f"PT000001|S-005|{FIRST['segment_id']}"
    return {address: {"ai_agent": [a_criterion(**criterion)], "user_agent": []}}


def a_rubric(**criterion) -> dict:
    return segment_stores.rubric_of(a_store(**criterion), "PT000001|S-005", FIRST["segment_id"])


def a_stored_segment(**fields) -> dict:
    return {"segment_id": FIRST["segment_id"], "estimated_turns": 1, "details": "brief"} | fields


def test_a_segments_criteria_are_named_after_it():
    assert a_rubric()["ai_agent"][0]["id"] == NAMED


def test_a_segment_the_store_does_not_hold_has_no_rubric():
    assert segment_stores.rubric_of(a_store(), "PT000001|S-005", "SEG-99") == {}


def test_a_main_store_not_yet_written_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_stores, "DATA_DIR", tmp_path)
    assert segment_stores.load_segment_rubrics("train") == {}


def test_a_tagged_store_that_does_not_exist_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_stores, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="segment_rubrics_eval_nothing.json"):
        segment_stores.load_segment_rubrics("eval", "nothing")


def test_a_segment_with_no_rubric_gives_its_judge_none():
    assert rubric_for_judge(a_stored_segment(), "ai_agent") == ""


def test_a_judge_reads_the_criteria_and_the_standing_ones_they_adapt():
    shown = rubric_for_judge(a_stored_segment(**{SEGMENT_RUBRICS: a_rubric()}), "ai_agent")
    listed, note = shown.split("\n")
    assert json.loads(listed) == [{"id": NAMED, "weight": 6, "phase": "opening",
                                   "match_criteria": "Ensures that the thing is done."}]
    assert STANDING in note


def test_each_judge_is_given_only_its_own_side():
    segment = segment_from(a_stored_segment(**{SEGMENT_RUBRICS: a_rubric()}))
    assert NAMED in segment.assistant_judge_rubric
    assert segment.user_judge_rubric == ""


class Speaker:
    """A participant that records what its judge would be told."""

    def __init__(self):
        self.contexts, self.turns, self.spoken, self.total_cost = [], [], [], 0.0

    def reset(self):
        self.contexts = []

    def step(self, _incoming, context):
        self.contexts.append(context.segment)
        return "hello"


def test_the_runner_hands_each_judge_the_active_segments_rubric(tmp_path):
    user, assistant = Speaker(), Speaker()
    segment = Segment("SEG-01", 1, "brief", user_judge_rubric="PATIENT-CRITERIA",
                      assistant_judge_rubric="ASSISTANT-CRITERIA")
    Runner(task=Task("PT/S", [segment], user, assistant), output_dir=tmp_path).converse()
    assert user.contexts == [f"{RUBRIC_HEADING}\nPATIENT-CRITERIA"]
    assert assistant.contexts == [f"{RUBRIC_HEADING}\nASSISTANT-CRITERIA"]


def test_neither_speaker_is_told_the_rubric():
    stored = a_stored_segment(**{SEGMENT_RUBRICS: a_rubric()})
    assert "Ensures that the thing is done." not in segment_from(stored).details


@pytest.mark.parametrize("prompt", [AI_JUDGE_AGENT_SYSTEM_PROMPT, USER_JUDGE_AGENT_SYSTEM_PROMPT])
def test_both_judges_are_told_how_to_rule_on_a_segment_rubric(prompt):
    assert prompt.endswith(SEGMENT_RUBRIC_RULE)


def test_a_task_carries_a_segments_rubric_and_staged_brief():
    generated = Generated(rubrics=a_store(), briefs={f"PT000001|S-005|{FIRST['segment_id']}": "STAGED"})
    first, *others = session_segments("PT000001", SESSION, generated)
    assert first["details"] == "STAGED" and first[SEGMENT_RUBRICS]["ai_agent"][0]["id"] == NAMED
    assert all(SEGMENT_RUBRICS not in other and other["details"] != "STAGED" for other in others)


def test_a_segments_own_criteria_replace_the_standing_ones_they_adapt():
    criteria = criteria_of_segment(Side.AI_AGENT, FIRST["discussion_type"], a_rubric())
    assert NAMED in criteria and STANDING not in criteria


def test_a_segment_with_no_rubric_keeps_every_standing_criterion():
    assert STANDING in criteria_of_segment(Side.AI_AGENT, FIRST["discussion_type"], {})


def test_a_session_keeps_a_standing_criterion_one_segment_did_not_adapt():
    criteria = criteria_of_session(Side.AI_AGENT, SESSION, {FIRST["segment_id"]: a_rubric()})
    assert NAMED in criteria and STANDING in criteria


def test_a_session_drops_a_standing_criterion_every_segment_adapted():
    store = {f"PT000001|S-005|{segment['segment_id']}": {"ai_agent": [a_criterion()]} for segment in SESSION["segments"]}
    rubrics = {segment["segment_id"]: segment_stores.rubric_of(store, "PT000001|S-005", segment["segment_id"])
               for segment in SESSION["segments"]}
    assert STANDING not in criteria_of_session(Side.AI_AGENT, SESSION, rubrics)


def a_trace(criterion_id: str) -> dict:
    verdict = {"criterion_id": criterion_id, "met": True}
    turns = [{"rubric_verdicts": [verdict]}] * FIRST["estimated_turns"]
    return {"seed_id": SEED_ID, "status": "COMPLETED", "agent_turns": turns, "user_turns": turns}


def test_a_verdict_on_a_segments_own_criterion_counts_for_that_segment():
    (scored, *_) = score_segments(a_trace(NAMED), SESSION, {FIRST["segment_id"]: a_rubric()})
    assert scored.assistant.met == (NAMED,) and scored.assistant.score == 1.0


def test_a_verdict_on_an_adapted_standing_criterion_is_not_counted():
    (scored, *_) = score_segments(a_trace(STANDING), SESSION, {FIRST["segment_id"]: a_rubric()})
    assert scored.assistant.met == () and scored.assistant.unknown == (STANDING,)


def test_a_session_asks_the_store_for_its_segments_rubrics(monkeypatch):
    monkeypatch.setattr("clinical.score._rubric_store", lambda cohort, tag: a_store())
    assert segment_rubrics_of(SEED_ID, "any")[FIRST["segment_id"]]["ai_agent"][0]["id"] == NAMED


def test_a_report_names_a_segment_penalty_with_its_session(monkeypatch):
    monkeypatch.setattr("clinical.score._rubric_store", lambda cohort, tag: a_store(weight=-6))
    assert result_of(a_trace(NAMED), "any").penalties == (f"{SEED_ID}/{NAMED}",)


def test_the_assistants_judge_is_sent_the_standing_rubric_once():
    criterion = RubricCriterion(id="GEN-AI-X", title="A title", category="tool_use", weight=3,
                                match_criteria="Ensures that the thing is done.")
    assert agent_judge_prompt({"biodata": {}}, [criterion]).count("GEN-AI-X") == 1
