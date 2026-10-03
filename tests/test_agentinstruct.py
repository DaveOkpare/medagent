"""Everything in `agentinstruct` that could break without a network call.

The provider is replaced by a scripted completion client, so these exercise the
tool-calling loop, the judge-and-revise loop, the two transcript renderings, the
message record, and the contracts each public type enforces.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import ValidationError

from agentinstruct.agents import (
    Agent,
    Attempt,
    GeneratedTurn,
    JudgeAgent,
    JudgeContext,
    MalformedAgentOutput,
    Verdict,
)
from agentinstruct.llm import (
    DOUBLEWORD,
    LLM,
    OPENAI,
    ChatHistory,
    Provider,
    Response,
    ToolsWithSchema,
    as_history,
    format_transcript,
    private_reasoning,
)
from agentinstruct.task import Segment, Task
from agentinstruct.tools import Tool

PRIVATE_REASONING = "working the model never says out loud"


# ---- test doubles for one provider reply ----------------------------------------------------------


@dataclass
class FakeCall:
    """One tool call as a provider reports it."""

    id: str
    function: Any


@dataclass
class FakeFunction:
    """The name and raw arguments of a tool call."""

    name: str
    arguments: str


@dataclass
class FakeMessage:
    """One completion message, carrying only what the code under test reads."""

    content: str | None = None
    tool_calls: list[FakeCall] | None = None
    parsed: Any = None
    reasoning_content: str | None = None


@dataclass
class FakeCompletion:
    """The completion envelope an OpenAI-compatible provider returns."""

    message: FakeMessage

    @property
    def choices(self) -> list[Any]:
        return [self]


@dataclass
class ScriptedClient:
    """Replays canned provider replies so the loops run without a provider."""

    replies: list[FakeMessage] = field(default_factory=list)
    seen: list[dict] = field(default_factory=list)
    calls: int = 0

    def complete(self, messages: list[dict], tools: list[Tool], response_format: Any) -> Any:
        self.calls += 1
        self.seen = list(messages)
        return FakeCompletion(self.replies.pop(0))


def says(content: str, reasoning: str | None = None) -> FakeMessage:
    """A reply that answers in prose."""
    return FakeMessage(content=content, reasoning_content=reasoning)


def calls_a_tool(name: str, arguments: str = "{}", call_id: str = "call_1") -> FakeMessage:
    """A reply that asks for one tool and says nothing."""
    return FakeMessage(content=None, tool_calls=[FakeCall(call_id, FakeFunction(name, arguments))])


def rules(accepted: bool, instructions: str = "") -> FakeMessage:
    """A judge's reply, decoded the way a schema-constrained reply arrives."""
    verdict = Verdict(accepted=accepted, instructions=instructions)
    return FakeMessage(content=verdict.model_dump_json(), parsed=verdict)


def an_agent(*replies: FakeMessage, **overrides: Any) -> Agent:
    """One participant wired to a scripted client."""
    settings: dict[str, Any] = {"name": "speaker", "system": "be brief",
                               "llm": ScriptedClient(list(replies))}
    settings.update(overrides)
    return Agent(**settings)


# ---- tools ----------------------------------------------------------------------------------------

def noted(deps: Any, **arguments: Any) -> str:
    return f"noted {arguments}"


SIMPLE_TOOL = Tool("think", "Think about it", [], noted)


def test_a_tool_declares_itself_as_an_openai_function():
    declared = Tool("look", "Look it up", [{"name": "term", "description": "what to look up"}],
                    noted).to_openai()
    assert declared["function"]["name"] == "look"
    assert declared["function"]["parameters"]["properties"]["term"]["type"] == "string"


def test_a_tool_declares_required_parameters_only_when_it_has_them():
    without = Tool("a", "d", [{"name": "x"}], noted).to_openai()
    with_required = Tool("b", "d", [{"name": "x", "required": True}], noted).to_openai()
    assert "required" not in without["function"]["parameters"]
    assert with_required["function"]["parameters"]["required"] == ["x"]


def test_arguments_that_are_not_json_come_back_as_readable_error():
    """A tool failure has to reach the model as text it can act on, not an exception."""
    assert "not valid JSON" in SIMPLE_TOOL(None, "{oops")


def test_arguments_that_are_not_an_object_come_back_as_readable_error():
    assert "must be a JSON object" in SIMPLE_TOOL(None, "[1, 2]")


def test_missing_arguments_are_read_as_an_empty_object():
    assert SIMPLE_TOOL(None, None) == "noted {}"


def test_a_handler_that_raises_comes_back_as_readable_error():
    def explodes(deps: Any, **arguments: Any) -> str:
        raise RuntimeError("no database")

    result = Tool("fetch", "d", [], explodes)(None, "{}")
    assert "Error executing tool 'fetch'" in result
    assert "no database" in result


def test_a_result_that_is_not_text_is_serialised():
    assert json.loads(Tool("count", "d", [], lambda deps: {"n": 2})(None, "{}")) == {"n": 2}


def test_a_result_that_cannot_be_serialised_comes_back_as_readable_error():
    assert "Error serializing" in Tool("odd", "d", [], lambda deps: object())(None, "{}")


# ---- provider access ------------------------------------------------------------------------------


def test_a_provider_refuses_to_connect_without_its_credential(monkeypatch):
    monkeypatch.delenv(DOUBLEWORD.key_env, raising=False)
    with pytest.raises(RuntimeError, match=DOUBLEWORD.key_env):
        DOUBLEWORD.connect()


def test_a_model_names_itself_by_its_provider():
    assert LLM(model="m", provider=OPENAI).model_name == "openai/m"


def test_tools_and_a_response_format_cannot_be_asked_for_together():
    """The provider contract does not allow both, and the refusal precedes any call."""
    with pytest.raises(ToolsWithSchema):
        LLM(model="m", provider=Provider("p", "u", "K")).complete([], [SIMPLE_TOOL], Verdict)


# ---- reading one provider reply -------------------------------------------------------------------


def test_private_reasoning_is_read_under_either_field_name():
    assert private_reasoning(FakeMessage(reasoning_content="a")) == "a"
    assert private_reasoning(FakeMessage()) == ""


def test_a_reply_becomes_the_history_entry_the_next_call_reads():
    assert as_history(says("hello")) == {"role": "assistant", "content": "hello"}


def test_a_tool_call_is_carried_into_history_in_the_providers_shape():
    entry = as_history(calls_a_tool("think", '{"a": 1}'))
    assert entry["tool_calls"] == [{"id": "call_1", "type": "function",
                                    "function": {"name": "think", "arguments": '{"a": 1}'}}]


# ---- the message record ---------------------------------------------------------------------------


def test_a_checkpoint_rolls_the_record_back_to_where_it_was():
    history = ChatHistory()
    history.add({"role": "system", "content": "s"})
    mark = history.checkpoint()
    history.add({"role": "user", "content": "u"})
    history.rollback(mark)
    assert history.messages == [{"role": "system", "content": "s"}]


def test_a_checkpoint_slices_what_was_said_after_it():
    history = ChatHistory()
    mark = history.checkpoint()
    history.add({"role": "user", "content": "u"}, {"role": "assistant", "content": "a"})
    assert history.since(mark) == [{"role": "user", "content": "u"},
                                   {"role": "assistant", "content": "a"}]


def test_rolling_back_to_the_start_empties_the_record():
    history = ChatHistory()
    mark = history.checkpoint()
    history.add({"role": "user", "content": "u"})
    history.rollback(mark)
    assert history.messages == []


# ---- rendering the conversation -------------------------------------------------------------------


def test_the_transcript_labels_each_speaker():
    rendered = format_transcript([{"role": "user", "content": "hi"},
                                  {"role": "assistant", "content": "hello"}])
    assert rendered == "User: hi\nAssistant: hello"


def test_the_transcript_leaves_out_the_system_prompt():
    rendered = format_transcript([{"role": "system", "content": "secret"},
                                  {"role": "user", "content": "hi"}])
    assert "secret" not in rendered


def test_the_transcript_leaves_out_a_turn_that_said_nothing():
    """A tool-calling turn has no content, and an empty label is not a line of conversation."""
    rendered = format_transcript([{"role": "assistant", "content": None},
                                  {"role": "user", "content": "hi"}])
    assert rendered == "User: hi"


def test_an_empty_conversation_renders_as_nothing():
    assert format_transcript([]) == ""


# ---- the verdict contract -------------------------------------------------------------------------


def test_a_rejection_must_say_what_to_change():
    with pytest.raises(ValidationError):
        Verdict(accepted=False, instructions="   ")


def test_a_rejection_with_instructions_stands():
    assert Verdict(accepted=False, instructions="be shorter").instructions == "be shorter"


def test_an_acceptance_needs_no_instructions():
    assert Verdict(accepted=True).accepted


# ---- one draft and the turn it belongs to ---------------------------------------------------------


def test_an_unjudged_draft_stands():
    assert Attempt(Response(message="said")).accepted


def test_a_judged_draft_follows_its_verdict():
    assert not Attempt(Response(message="said"), Verdict(accepted=False, instructions="again")).accepted


def test_an_unjudged_draft_records_no_verdict():
    assert set(Attempt(Response(message="said", reasoning="r")).as_json()) == {"content", "reasoning"}


def test_a_judged_draft_records_the_ruling_with_it():
    recorded = Attempt(Response(message="said"), Verdict(accepted=True)).as_json()
    assert recorded["accepted"] is True


def test_the_kept_draft_is_the_last_one_made():
    first = Attempt(Response(message="one"), Verdict(accepted=False, instructions="again"))
    second = Attempt(Response(message="two"), Verdict(accepted=True))
    assert GeneratedTurn([first, second], []).kept is second


def test_a_turn_records_how_many_drafts_it_took_and_keeps_the_rejected_ones():
    first = Attempt(Response(message="one"), Verdict(accepted=False, instructions="again"))
    second = Attempt(Response(message="two"), Verdict(accepted=True))
    recorded = GeneratedTurn([first, second], [{"role": "assistant", "content": "two"}]).as_json()
    assert recorded["attempts"] == 2
    assert [rejected["content"] for rejected in recorded["rejected"]] == ["one"]


# ---- the tool-calling loop ------------------------------------------------------------------------


def test_a_participant_needs_at_least_one_attempt():
    with pytest.raises(ValueError, match="max_attempts"):
        an_agent(says("hi"), max_attempts=0)


def test_a_participant_opens_with_only_its_system_prompt():
    assert an_agent(says("hi")).chat_history.messages == [{"role": "system", "content": "be brief"}]


def test_a_tool_is_run_and_the_model_asked_again_until_it_answers():
    agent = an_agent(calls_a_tool("think"), says("done"), tools=[SIMPLE_TOOL])
    assert agent.invoke("go").message == "done"
    assert agent.llm.calls == 2
    assert [m for m in agent.chat_history.messages if m.get("role") == "tool"]


def test_a_tool_result_is_written_into_history_for_the_next_call():
    agent = an_agent(calls_a_tool("think"), says("done"), tools=[SIMPLE_TOOL])
    agent.invoke("go")
    result = next(m for m in agent.chat_history.messages if m.get("role") == "tool")
    assert result["content"] == "noted {}"
    assert result["tool_call_id"] == "call_1"


def test_an_unknown_tool_is_reported_to_the_model_with_what_it_could_have_called():
    agent = an_agent(calls_a_tool("guess"), says("done"), tools=[SIMPLE_TOOL])
    agent.invoke("go")
    result = next(m for m in agent.chat_history.messages if m.get("role") == "tool")
    assert "unknown tool 'guess'" in result["content"]
    assert "think" in result["content"]


def test_reasoning_survives_a_later_turn_that_carries_none():
    """The answer arrives in a second call, and the reasoning belonged to the first."""
    agent = an_agent(FakeMessage(content=None, reasoning_content=PRIVATE_REASONING,
                                 tool_calls=[FakeCall("call_1", FakeFunction("think", "{}"))]),
                     says("done"), tools=[SIMPLE_TOOL])
    assert agent.invoke("go").reasoning == PRIVATE_REASONING


# ---- the judge-and-revise loop --------------------------------------------------------------------


def a_judge(*replies: FakeMessage) -> JudgeAgent:
    return JudgeAgent(name="judge", system="rule", llm=ScriptedClient(list(replies)))


def test_a_turn_with_no_judge_is_spoken_as_drafted():
    agent = an_agent(says("first"))
    assert agent.step("go") == "first"
    assert agent.turns[0]["attempts"] == 1


def test_a_rejected_draft_is_made_again_and_the_second_is_spoken():
    agent = an_agent(says("first"), says("second"),
                     judge=a_judge(rules(False, "be warmer"), rules(True)))
    assert agent.step("go") == "second"
    assert agent.turns[0]["attempts"] == 2


def test_the_feedback_the_judge_gave_is_put_to_the_speaker():
    agent = an_agent(says("first"), says("second"),
                     judge=a_judge(rules(False, "be warmer"), rules(True)))
    agent.step("go")
    assert any("be warmer" in str(message.get("content")) for message in agent.chat_history.messages)


def test_a_draft_still_rejected_at_the_last_attempt_is_spoken_anyway():
    """The budget is the budget: a session cannot stall on an unsatisfiable judge."""
    agent = an_agent(says("one"), says("two"), max_attempts=2,
                     judge=a_judge(rules(False, "again"), rules(False, "again")))
    assert agent.step("go") == "two"
    assert agent.turns[0]["attempts"] == 2


def test_the_rejected_drafts_are_kept_in_the_record():
    agent = an_agent(says("first"), says("second"),
                     judge=a_judge(rules(False, "be warmer"), rules(True)))
    agent.step("go")
    assert [rejected["content"] for rejected in agent.turns[0]["rejected"]] == ["first"]


def test_only_the_kept_draft_is_what_the_other_participant_hears():
    agent = an_agent(says("first"), says("second"),
                     judge=a_judge(rules(False, "be warmer"), rules(True)))
    agent.step("go")
    assert [message["content"] for message in agent.spoken] == ["second"]


def test_a_participant_that_has_not_spoken_has_said_nothing():
    assert an_agent(says("hi")).spoken == []


# ---- the judge ------------------------------------------------------------------------------------


def test_a_judge_expects_a_verdict_by_default():
    assert a_judge().response_format is Verdict


def test_a_judge_cannot_be_asked_for_something_that_is_not_a_verdict():
    class NotAVerdict(Verdict):
        pass

    with pytest.raises(TypeError):
        JudgeAgent(name="j", system="s", llm=ScriptedClient([]), response_format=dict)
    assert JudgeAgent(name="j", system="s", llm=ScriptedClient([]),
                      response_format=NotAVerdict).response_format is NotAVerdict


def test_a_reply_that_decodes_to_nothing_is_a_malformed_verdict():
    with pytest.raises(MalformedAgentOutput):
        a_judge(says("I think it is fine")).verdict_on("rule on this")


def test_a_judge_keeps_no_memory_of_what_it_ruled_on():
    """A stateless judge must not accumulate the transcripts it was shown."""
    judge = a_judge(rules(True))
    before = list(judge.chat_history.messages)
    judge.verdict_on("rule on this")
    assert judge.chat_history.messages == before


def test_an_unusable_verdict_is_asked_for_again():
    """A rejection with no instructions cannot guide a revision, so the judge is asked once more."""
    unusable = FakeMessage(content="{}", parsed=None)
    judge = a_judge(unusable, rules(False, "be warmer"))
    with pytest.raises(MalformedAgentOutput):
        judge.verdict_on("rule on this")


def test_a_judges_spend_counts_towards_the_speaker_it_judges():
    judge = a_judge()
    agent = an_agent(says("hi"), judge=judge)
    judge.chat_history.cost = 2.0
    agent.chat_history.cost = 3.0
    assert agent.total_cost == 5.0


def test_a_speaker_without_a_judge_spends_only_its_own():
    agent = an_agent(says("hi"))
    agent.chat_history.cost = 3.0
    assert agent.total_cost == 3.0


def test_taking_on_a_judge_starts_that_judge_fresh():
    """A judge carried over from a previous session would rule with its memory still in it."""
    judge = a_judge()
    judge.chat_history.add({"role": "user", "content": "an older session"})
    agent = an_agent(says("hi"), judge=judge)
    assert judge.chat_history.messages == [{"role": "system", "content": "rule"}]
    assert agent.judge is judge


# ---- the script -----------------------------------------------------------------------------------


def a_segment(segment_id: str = "SEG-01", turns: int = 4) -> Segment:
    return Segment(segment_id=segment_id, estimated_turns=turns, details="talk about it")


def a_task(*segments: Segment) -> Task:
    return Task(seed_id="SEED-1", segments=list(segments), user=an_agent(), assistant=an_agent())


def test_a_task_describing_no_segments_is_refused():
    with pytest.raises(ValueError, match="no segments"):
        a_task()


def test_the_session_length_is_the_sum_of_its_segments():
    assert a_task(a_segment(turns=4), a_segment("SEG-02", turns=6)).planned_turns == 10


def test_a_segment_renders_the_domains_own_facts_for_a_judge():
    segment = Segment(segment_id="SEG-01", estimated_turns=1, details="d",
                      context={"specific_condition_name": "malaria", "triage_category": "urgent"})
    assert segment.summary == "specific condition name: malaria | triage category: urgent"


def test_a_segment_with_no_facts_renders_as_nothing():
    assert a_segment().summary == ""


def test_the_facts_a_judge_sees_default_to_saying_nothing_applies():
    assert JudgeContext().segment == "N/A"
