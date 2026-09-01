"""Everything that could break without a network call: the acceptance bar, the
retry loop, the split between an agent's working history and the conversation,
what the trace keeps, task loading, and the two output contracts.
"""

import json

import pytest
from pydantic import BaseModel, ValidationError

from agentinstruct.env import (
    AgentEnv,
    Attempt,
    Env,
    JudgeEnv,
    MalformedAgentOutput,
    Reflection,
    RunConfig,
    UserEnv,
)
from agentinstruct.llm import (
    OPENAI,
    Agent,
    ChatTurn,
    LLM,
    Response,
    ToolsWithSchema,
    format_transcript,
    private_reasoning,
)
from agentinstruct.runner import Runner
from agentinstruct.task import PromptKey, Task
from agentinstruct.tools import Tool, calculate_bmi

COST_PER_CALL = 0.01
PRIVATE_REASONING = "私 working the model never says out loud"

CONFIG = RunConfig(model="m", provider=OPENAI)


class ScriptedLLM:
    """Replays canned replies so the loop can be tested without a provider.

    A string is a talker's turn and comes back as prose with reasoning beside
    it; a model is a judge's verdict and comes back decoded, the way a
    schema-constrained reply does.
    """

    def __init__(self, *replies: str | BaseModel) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.tools: dict = {}

    def chat(self, messages: list[dict]) -> ChatTurn:
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, BaseModel):
            spoken = reply.model_dump_json()
            return ChatTurn(
                messages=[{"role": "assistant", "content": spoken}],
                done=True,
                content=spoken,
                cost=COST_PER_CALL,
                parsed=reply,
            )
        return ChatTurn(
            messages=[{"role": "assistant", "content": reply}],
            done=True,
            content=reply,
            cost=COST_PER_CALL,
            reasoning=PRIVATE_REASONING,
        )


class ToolCallingLLM:
    """Calls one tool, then answers -- so the record can be checked for tool traffic."""

    def __init__(self, final_reply: str) -> None:
        self.final_reply = final_reply
        self.answered = False
        self.tools: dict = {}

    def chat(self, messages: list[dict]) -> ChatTurn:
        if self.answered:
            return ChatTurn(
                messages=[{"role": "assistant", "content": self.final_reply}],
                done=True,
                content=self.final_reply,
                cost=COST_PER_CALL,
            )
        self.answered = True
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "think", "arguments": "{}"},
        }
        return ChatTurn(
            messages=[
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "name": "think", "content": "ok"},
            ],
            done=False,
            content=None,
            cost=COST_PER_CALL,
        )


class AnswersWithToolCall:
    """Answers in the same message as its tool call, then returns nothing."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.answered = False
        self.tools: dict = {}

    def chat(self, messages: list[dict]) -> ChatTurn:
        if self.answered:
            return ChatTurn(
                messages=[{"role": "assistant", "content": None}],
                done=True,
                content=None,
                cost=COST_PER_CALL,
            )
        self.answered = True
        call = {"id": "c1", "type": "function", "function": {"name": "think", "arguments": "{}"}}
        return ChatTurn(
            messages=[
                {"role": "assistant", "content": self.answer, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "name": "think", "content": "ok"},
            ],
            done=False,
            content=self.answer,
            cost=COST_PER_CALL,
        )


def a_task(total_turns: int = 5, **prompts: str) -> Task:
    defaults = {
        PromptKey.USER: "you are the patient",
        PromptKey.ASSISTANT: "you are the assistant",
    }
    return Task(seed_id="PT000001/S-001", total_turns=total_turns, prompts=defaults | prompts)


def accept() -> Reflection:
    return Reflection(accepted=True, reason="r", instructions="")


def reject(instructions: str = "fix it") -> Reflection:
    return Reflection(accepted=False, reason="r", instructions=instructions)


def judged_env(*, drafts: list[str], verdicts: list[Reflection], max_attempts: int = 2) -> Env:
    """A talker whose judge is scripted, so the retry loop can be driven exactly."""
    judge = JudgeEnv(name="judge", system="s", model="m", provider=OPENAI)
    env = Env(
        name="user_agent",
        system="s",
        model="m",
        provider=OPENAI,
        judge=judge,
        max_attempts=max_attempts,
    )
    env.agent.llm = ScriptedLLM(*drafts)
    judge.agent.llm = ScriptedLLM(*verdicts)
    return env


class TestVerdict:
    """The judge decides; nothing here thresholds a score."""

    def test_an_accepting_verdict_stands(self):
        assert Reflection(accepted=True, reason="r").accepted

    def test_a_rejecting_verdict_stands(self):
        assert not Reflection(accepted=False, reason="r", instructions="fix it").accepted

    def test_a_rejection_must_say_what_to_change(self):
        """Blank feedback spends an attempt and buys nothing: the retry asks the
        model to revise without saying toward what."""
        with pytest.raises(ValidationError, match="instructions"):
            reject("")

    def test_an_accept_needs_no_instructions(self):
        assert accept().instructions == ""

    def test_a_verdict_that_does_not_say_is_refused(self):
        """An unjudged turn must not walk into the dataset because nobody was
        willing to fail it."""
        with pytest.raises(ValidationError, match="accepted"):
            Reflection(reason="r", instructions="")

    def test_instructions_default_to_empty_on_an_accept(self):
        assert Reflection(accepted=True, reason="r").instructions == ""

    def test_rubric_verdicts_survive_the_binary(self):
        verdict = Reflection(
            accepted=False,
            reason="r",
            instructions="fix it",
            rubric_verdicts=[{"criterion_id": "MA-01", "met": False}],
        )
        assert verdict.rubric_verdicts[0].criterion_id == "MA-01"

    def test_an_unjudged_attempt_stands(self):
        assert Attempt(Response(message="m")).accepted


class TestTaskFile:
    def raw(self) -> dict:
        return {
            "seed_id": "PT000001/S-001",
            "total_turns": 4,
            "prompts": {"user": "be the patient", "assistant": "be the assistant"},
        }

    def written(self, tmp_path, raw: dict):
        path = tmp_path / "task.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_a_task_file_round_trips(self, tmp_path):
        task = Task.load(self.written(tmp_path, self.raw()))
        assert task.prompts[PromptKey.USER] == "be the patient"

    def test_a_missing_required_field_names_itself(self, tmp_path):
        incomplete = self.raw()
        del incomplete["total_turns"]
        with pytest.raises(KeyError, match="total_turns"):
            Task.load(self.written(tmp_path, incomplete))

    def test_a_task_without_both_talkers_is_rejected(self, tmp_path):
        """A judge-only task file would build a runner that cannot converse."""
        one_sided = self.raw()
        del one_sided["prompts"]["assistant"]
        with pytest.raises(ValueError, match="assistant"):
            Task.load(self.written(tmp_path, one_sided))

    def test_an_absent_judge_leaves_its_participant_unjudged(self):
        assert JudgeEnv.from_task(a_task(), PromptKey.USER_JUDGE, CONFIG) is None

    def test_a_present_judge_is_wired_to_its_participant(self):
        task = a_task(**{PromptKey.USER_JUDGE: "score the patient"})
        assert UserEnv.from_task(task, CONFIG).judge is not None

    def test_only_a_judge_constrains_the_shape_of_its_reply(self):
        """A talker owes a sentence and is left alone; a judge owes a decision
        and the provider is made to enforce one."""
        assert (AgentEnv.response_model, UserEnv.response_model) == (None, None)
        assert JudgeEnv.response_model is Reflection
        assert JudgeEnv.response_model is Reflection

    def test_the_assistant_carries_the_toolset_and_the_patient_does_not(self):
        task = a_task()
        tools = [Tool(name="t", description="d", params=[], handler=lambda: "x")]
        config = RunConfig(model="m", provider=OPENAI, toolset=tools)
        assert AgentEnv.from_task(task, config).toolset == tools
        assert UserEnv.from_task(task, config).toolset == []


class TestVerdictDecoding:
    """The provider constrains a judge's shape; this is the check that it held."""

    def judge(self, *replies: str | Reflection) -> JudgeEnv:
        judge = JudgeEnv(name="user_judge", system="s", model="m", provider=OPENAI)
        judge.agent.llm = ScriptedLLM(*replies)
        return judge

    def test_a_decoded_verdict_is_returned(self):
        assert self.judge(reject("be better")).rule("judge it").instructions == "be better"

    def test_a_reply_that_decoded_to_nothing_is_a_named_error(self):
        """A refusal or a length cutoff is the only way past a strict schema, and
        neither is a verdict."""
        with pytest.raises(MalformedAgentOutput, match="user_judge"):
            self.judge("Sure! Here you go:").rule("judge it")


class TestPrivateReasoning:
    """Providers disagree on the field name; litellm used to paper over it."""

    class Message:
        def __init__(self, **fields) -> None:
            self.__dict__.update(fields)

    def test_the_doubleword_field_is_read(self):
        assert private_reasoning(self.Message(reasoning_content="thinking")) == "thinking"

    def test_the_together_field_is_read(self):
        assert private_reasoning(self.Message(reasoning="thinking")) == "thinking"

    def test_a_model_that_does_not_reason_yields_an_empty_string(self):
        assert private_reasoning(self.Message(content="hi")) == ""

    def test_an_empty_field_falls_through_to_the_other_name(self):
        assert private_reasoning(self.Message(reasoning_content="", reasoning="t")) == "t"


class TestAgentHistory:
    def agent(self, *replies: str) -> Agent:
        return Agent(name="a", system_prompt="s", llm=ScriptedLLM(*replies))

    def test_rollback_discards_the_turn_but_keeps_the_cost(self):
        agent = self.agent("one", "two")
        mark = agent.checkpoint()
        agent.step("first")
        agent.rollback(mark)
        assert agent.messages == [{"role": "system", "content": "s"}]
        assert agent.total_cost == COST_PER_CALL

    def test_an_answer_given_alongside_a_tool_call_is_not_lost(self):
        """Models often answer and call a tool in one message, then return an
        empty follow-up once the tool result lands."""
        agent = Agent(name="a", system_prompt="s", llm=AnswersWithToolCall("the answer"))
        assert agent.step("go").message == "the answer"

    def test_the_transcript_labels_roles_absolutely(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "my chest hurts"},
            {"role": "assistant", "content": "since when?"},
        ]
        assert format_transcript(messages) == "Patient: my chest hurts\nAssistant: since when?"


class TestCleanHistory:
    def env(self, *drafts: str) -> Env:
        env = Env(name="a", system="s", model="m", provider=OPENAI)
        env.agent.llm = ScriptedLLM(*drafts)
        return env

    def test_the_history_is_an_ordinary_two_message_exchange(self):
        env = self.env("since when?")
        env.step("my chest hurts")
        assert env.agent.messages == [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "my chest hurts"},
            {"role": "assistant", "content": "since when?"},
        ]

    def test_the_reasoning_never_enters_the_history(self):
        env = self.env("since when?")
        env.step("my chest hurts")
        assert PRIVATE_REASONING not in json.dumps(env.agent.messages)

    def test_the_reasoning_is_kept_on_the_turn_record(self):
        """A trace reader should see why a turn was written the way it was."""
        env = self.env("since when?")
        env.step("my chest hurts")
        assert env.turns[0]["reasoning"] == PRIVATE_REASONING

    def test_the_rejected_round_stays_so_the_agent_can_steer_by_it(self):
        env = judged_env(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        env.step("my chest hurts")
        assert [m["role"] for m in env.agent.messages] == [
            "system", "user", "assistant", "user", "assistant",
        ]
        spoken = [m["content"] for m in env.agent.messages[1:]]
        assert [spoken[0], spoken[1], spoken[3]] == ["my chest hurts", "bad", "better"]
        assert spoken[2].startswith("Judge feedback: be better")

    def test_the_rejected_draft_keeps_its_reasoning_out_of_the_history_too(self):
        env = judged_env(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        env.step("hello")
        assert PRIVATE_REASONING not in json.dumps(env.agent.messages)


class TestUserScript:
    def env(self, *drafts: str, total_turns: int = 3) -> UserEnv:
        env = UserEnv.from_task(a_task(total_turns=total_turns), CONFIG)
        env.agent.llm = ScriptedLLM(*drafts)
        return env

    def test_the_opening_turn_is_told_the_session_started(self):
        env = self.env("hello")
        env.step("")
        assert "session has started" in env.agent.messages[1]["content"]

    def test_the_patient_is_told_where_it_is_in_the_session(self):
        env = self.env("hello")
        env.step("")
        assert "[Turn 1 of 3]" in env.agent.messages[1]["content"]

    def test_the_turn_marker_advances_with_the_session(self):
        env = self.env("one", "two")
        env.step("")
        env.step("and then?")
        assert "[Turn 2 of 3]" in env.agent.messages[3]["content"]

    def test_the_assistant_is_not_told_the_turn_count(self):
        """The script is the patient's alone; the assistant must not see it."""
        env = AgentEnv.from_task(a_task(), CONFIG)
        env.agent.llm = ScriptedLLM("since when?")
        env.step("my chest hurts")
        assert env.agent.messages[1] == {"role": "user", "content": "my chest hurts"}


class TestRejectionSampling:
    def test_a_passing_draft_is_returned_on_the_first_attempt(self):
        env = judged_env(drafts=["good"], verdicts=[accept()])
        assert env.step("hello") == "good"
        assert env.turns[0]["attempts"] == 1
        assert env.turns[0]["accepted"]

    def test_a_rejected_draft_is_resampled_and_the_revision_returned(self):
        env = judged_env(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        assert env.step("hello") == "better"
        assert env.turns[0]["attempts"] == 2

    def test_the_revision_is_asked_for_with_the_judge_feedback(self):
        env = judged_env(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        seen = []
        original = env.agent.llm.chat
        env.agent.llm.chat = lambda messages: (
            seen.append(messages[-1]["content"]),
            original(messages),
        )[1]
        env.step("hello")
        assert seen[1].startswith("Judge feedback: be better")

    def test_the_feedback_is_labelled_so_it_is_not_answered_as_a_reply(self):
        """Feedback and the other party's next line arrive in the same slot; an
        unlabelled critique gets answered instead of acted on."""
        env = judged_env(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        env.step("hello")
        feedback = env.agent.messages[3]["content"]
        assert feedback.startswith("Judge feedback: ")
        assert "Revise your last turn" in feedback

    def test_exhausting_attempts_keeps_the_draft_and_records_the_failure(self):
        env = judged_env(
            drafts=["bad", "still bad"],
            verdicts=[reject("fix"), reject("fix")],
        )
        assert env.step("hello") == "still bad"
        assert env.turns[0]["accepted"] is False

    def test_an_unjudged_env_accepts_its_first_draft(self):
        env = UserEnv.from_task(a_task(), CONFIG)
        env.agent.llm = ScriptedLLM("only")
        assert env.step("hello") == "only"
        assert "accepted" not in env.turns[0]

    def test_judging_does_not_accumulate_across_turns(self):
        """The tenth review must cost what the first did."""
        env = judged_env(
            drafts=["one", "two"],
            verdicts=[accept(), accept()],
        )
        env.step("hello")
        after_first = len(env.judge.agent.messages)
        env.step("hello again")
        assert len(env.judge.agent.messages) == after_first

    def test_the_judge_is_handed_the_draft_and_the_transcript(self):
        env = judged_env(drafts=["good"], verdicts=[accept()])
        seen = []
        env.judge.agent.llm.chat = lambda messages: (
            seen.append(messages[-1]["content"]),
            ChatTurn(
                messages=[{"role": "assistant", "content": "verdict"}],
                done=True,
                content="verdict",
                cost=0.0,
                parsed=accept(),
            ),
        )[1]
        env.step("hello", "Patient: hello")
        assert "good" in seen[0]
        assert "Patient: hello" in seen[0]

    def test_the_turn_record_carries_the_raw_messages(self):
        env = judged_env(drafts=["good"], verdicts=[accept()])
        env.step("hello")
        messages = env.turns[0]["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[-1]["content"] == "good"

    def test_tool_calls_survive_into_the_turn_record(self):
        env = AgentEnv.from_task(a_task(), CONFIG)
        env.agent.llm = ToolCallingLLM("done")
        env.step("hello")
        roles = [m["role"] for m in env.turns[0]["messages"]]
        assert "tool" in roles
        assert any(m.get("tool_calls") for m in env.turns[0]["messages"])

    def test_cost_includes_the_judge(self):
        env = judged_env(drafts=["good"], verdicts=[accept()])
        env.step("hello")
        assert env.total_cost == pytest.approx(COST_PER_CALL * 2)

    def test_a_zero_attempt_budget_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="at least 1"):
            Env(
                name="n",
                system="s",
                model="m",
                provider=OPENAI,
                max_attempts=0,
            )


class CountingEnv(Env):
    """Generates turns until its limit, then fails -- standing in for an outage."""

    def __init__(self, limit: int) -> None:
        super().__init__(name="counting", system="s", model="m", provider=OPENAI)
        self.limit = limit

    def step(self, incoming: str, transcript: str = "") -> str:
        if len(self._turns) >= self.limit:
            msg = "provider outage"
            raise RuntimeError(msg)
        self._turns.append({"content": f"turn {len(self._turns) + 1}", "messages": []})
        return "message"


def a_runner(tmp_path, *, assistant_limit: int, user_limit: int = 99) -> Runner:
    return Runner(
        task=a_task(),
        user=CountingEnv(limit=user_limit),
        assistant=CountingEnv(limit=assistant_limit),
        output_dir=tmp_path,
    )


class TestTracePersistence:
    def test_a_crash_midway_keeps_the_turns_already_generated(self, tmp_path):
        trace = a_runner(tmp_path, assistant_limit=2).run()
        assert trace["status"] == "FAILED"
        assert trace["metrics"]["generated_turns"] == 3
        assert len(trace["agent_turns"]) == 2

    def test_the_trace_is_on_disk_before_the_session_ends(self, tmp_path):
        runner = a_runner(tmp_path, assistant_limit=2)
        runner.run()
        written = json.loads(runner.trace_path.read_text())
        assert written["metrics"]["generated_turns"] == 3


class TestSftConversation:
    def test_turns_alternate_user_then_assistant(self, tmp_path):
        trace = a_runner(tmp_path, assistant_limit=99).run()
        assert [m["role"] for m in trace["messages"]] == ["user", "assistant"] * 5

    def test_only_complete_exchanges_are_emitted(self, tmp_path):
        """A session that dies after the patient spoke must not end on a user
        turn with no reply."""
        trace = a_runner(tmp_path, assistant_limit=2).run()
        assert len(trace["messages"]) == 4
        assert trace["messages"][-1]["role"] == "assistant"

    def test_a_reset_runner_does_not_append_to_the_previous_session(self, tmp_path):
        runner = a_runner(tmp_path, assistant_limit=99)
        runner.run()
        runner.reset()
        trace = runner.run()
        assert len(trace["messages"]) == 10

    def test_the_transcript_a_judge_reads_holds_no_scaffolding(self, tmp_path):
        runner = a_runner(tmp_path, assistant_limit=99)
        runner.run()
        assert "[Turn" not in runner.transcript
        assert runner.transcript.startswith("Patient: message")


class TestToolSchema:
    def tool(self) -> Tool:
        return Tool(
            name="t",
            description="d",
            params=[{"name": "x", "type": "string", "required": True}],
            handler=lambda x: f"got {x}",
        )

    def test_required_params_reach_the_schema(self):
        assert self.tool().to_openai()["function"]["parameters"]["required"] == ["x"]

    def test_optional_params_leave_required_off_the_schema(self):
        optional = Tool(name="t", description="d", params=[{"name": "x"}], handler=lambda x: x)
        assert "required" not in optional.to_openai()["function"]["parameters"]

    def test_a_tool_schema_is_not_strict(self):
        """Strict is what `chat.completions.parse` demands and what stops
        gpt-oss-120b calling tools at all, so no tool advertises it."""
        assert "strict" not in self.tool().to_openai()["function"]

    def test_a_failing_handler_answers_the_model_instead_of_raising(self):
        exploding = Tool(name="t", description="d", params=[], handler=lambda: 1 / 0)
        assert "ZeroDivisionError" in exploding()


class TestToolsWithSchema:
    """Every model tested wrote the tool's name into the reply instead of
    calling anything once a schema was set, so the pair is refused up front."""

    def llm(self, *, tools: bool, response_model: type[BaseModel] | None) -> LLM:
        held = {"t": Tool(name="t", description="d", params=[], handler=lambda: "ok")}
        return LLM(
            model="m",
            provider=OPENAI,
            tools=held if tools else {},
            response_model=response_model,
        )

    def test_holding_both_is_refused_before_any_call(self):
        with pytest.raises(ToolsWithSchema, match="response model"):
            self.llm(tools=True, response_model=Reflection).complete([])

    def test_the_error_names_the_model_and_its_provider(self):
        with pytest.raises(ToolsWithSchema, match="openai/m"):
            self.llm(tools=True, response_model=Reflection).complete([])


class TestBmi:
    @pytest.mark.parametrize(
        "weight_kg,expected",
        [(50, "underweight"), (70, "normal"), (85, "overweight"), (100, "obese")],
    )
    def test_each_band_is_reachable(self, weight_kg, expected):
        assert calculate_bmi(weight_kg=weight_kg, height_cm=175)["category"] == expected

    @pytest.mark.parametrize("weight_kg,height_cm", [(0, 175), (70, 0), (-1, 175)])
    def test_a_non_positive_measurement_is_rejected(self, weight_kg, height_cm):
        with pytest.raises(ValueError, match="positive"):
            calculate_bmi(weight_kg=weight_kg, height_cm=height_cm)


class TestFeedbackLog:
    """Nothing reads the feedback back to a model today. It is kept anyway: a
    critique that was thrown away cannot be recovered later."""

    def turn(self, *, verdicts: list[Reflection], drafts: list[str]) -> dict:
        env = judged_env(drafts=drafts, verdicts=verdicts)
        env.step("hello")
        return env.turns[0]

    def test_an_accepted_turn_keeps_its_judge_instructions(self):
        turn = self.turn(
            drafts=["good"],
            verdicts=[Reflection(accepted=True, reason="r", instructions="tighten it")],
        )
        assert turn["instructions"] == "tighten it"

    def test_a_rejected_attempt_is_kept_with_the_feedback_that_rejected_it(self):
        turn = self.turn(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        assert [r["content"] for r in turn["rejected"]] == ["bad"]
        assert turn["rejected"][0]["instructions"] == "be better"
        assert turn["rejected"][0]["accepted"] is False

    def test_a_rejected_attempt_keeps_its_reasoning(self):
        turn = self.turn(
            drafts=["bad", "better"],
            verdicts=[reject("be better"), accept()],
        )
        assert turn["rejected"][0]["reasoning"] == PRIVATE_REASONING

    def test_a_turn_that_ran_out_of_budget_keeps_every_critique(self):
        turn = self.turn(
            drafts=["bad", "still bad"],
            verdicts=[reject("first note"), reject("second note")],
        )
        assert turn["accepted"] is False
        assert turn["instructions"] == "second note"
        assert turn["rejected"][0]["instructions"] == "first note"

    def test_a_first_time_pass_has_nothing_rejected(self):
        assert self.turn(drafts=["good"], verdicts=[accept()])["rejected"] == []



class TestTwoHistories:
    def runner(self, tmp_path) -> Runner:
        runner = Runner(
            task=a_task(total_turns=1),
            user=UserEnv.from_task(a_task(total_turns=1, user_judge="score it"), CONFIG),
            assistant=AgentEnv.from_task(a_task(total_turns=1), CONFIG),
            output_dir=tmp_path,
        )
        runner.user.max_attempts = 2
        runner.user.agent.llm = ScriptedLLM("bad", "better")
        runner.user.judge.agent.llm = ScriptedLLM(
            reject("be better"), accept()
        )
        runner.assistant.agent.llm = ScriptedLLM("since when?")
        return runner

    def test_the_conversation_holds_only_the_accepted_turn(self, tmp_path):
        trace = self.runner(tmp_path).run()
        assert [m["content"] for m in trace["messages"]] == ["better", "since when?"]

    def test_the_agents_working_history_holds_the_rejected_round(self, tmp_path):
        runner = self.runner(tmp_path)
        runner.run()
        assert "bad" in json.dumps(runner.user.agent.messages)
        assert "Judge feedback: be better" in json.dumps(runner.user.agent.messages)

    def test_the_other_participant_never_sees_the_rejected_round(self, tmp_path):
        runner = self.runner(tmp_path)
        runner.run()
        assert "bad" not in json.dumps(runner.assistant.agent.messages)
        assert "be better" not in json.dumps(runner.assistant.agent.messages)
