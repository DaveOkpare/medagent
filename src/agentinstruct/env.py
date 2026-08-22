"""One conversational participant, in one class.

Five agents can run in a session: `UserEnv` and `AgentEnv` talk, and up to three
`JudgeEnv`s score what they say -- one per talker, plus an optional judge over
the finished transcript. All five are the same machine (a system prompt, an LLM,
a bill), so all five are `Env`. What a subclass adds is the constructor that
pulls its own prompt out of a task, and -- for a judge -- a `rule` method that
returns a verdict instead of a message.

A talker keeps its own working history, which is not the conversation. Alongside
the other party's messages and its own replies it holds every draft a judge
turned down and the feedback that turned it down, because an agent that cannot
see the correction cannot steer by it. The clean user/assistant exchange -- the
accepted turns only -- is the runner's, and that is what a reader and a training
set see.

Every reply is shape-constrained at the provider: an agent's `response_format`
is the model its answer must validate against, so nothing here guesses at where
a JSON object starts. The wrapper is unwrapped out of both histories, so no
agent ever reads another's private reasoning, or its own. The reasoning survives
on the turn record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Self, TypeVar

from pydantic import BaseModel, Field, ValidationError

from schema.rubrics import RubricVerdict

from agentinstruct.llm import LLM, Agent, ModelProvider
from agentinstruct.task import PromptKey, Task
from agentinstruct.tools import Tool

MAX_ATTEMPTS = 3
NO_MESSAGE = ""

MALFORMED_FEEDBACK = (
    "Judge feedback: your last reply did not match the required schema. Reply "
    "with exactly that object, and make any tool call through the tool interface "
    "rather than by putting its arguments in your reply."
)

# Labelled so the model reads the message as a critique of what it just said
# rather than as the other participant's next line -- both arrive in the same
# `user` slot, and an unlabelled critique gets answered instead of acted on.
JUDGE_FEEDBACK = (
    "Judge feedback: {instructions}\n\n"
    "Revise your last turn to address this and reply again with the corrected "
    "turn only. Do not mention the feedback or that you revised anything."
)

JUDGE_REQUEST = (
    "Conversation so far, oldest first:\n{transcript}\n\n"
    "Proposed turn:\n{draft}\n\n"
    "Judge it now, per your system instructions."
)


class MalformedAgentOutput(ValueError):
    """An agent's reply did not validate against the schema it was constrained to."""


class Draft(BaseModel):
    """One proposed turn, split into what the other party may see and what it
    may not."""

    message: str = Field(min_length=1, description="The turn itself, as the other party sees it")
    reasoning: str = Field(default="", description="Private working, never shown to anyone else")


class Reflection(BaseModel):
    """A judge's reading of one proposed turn, or of a finished session.

    The verdict is the judge's own: there is no score to threshold here, so a
    turn is accepted exactly when the judge says it is. A reply that fails to
    say raises rather than defaulting -- an unjudged turn must not walk into the
    dataset because nobody was willing to fail it.
    """

    accepted: bool = Field(description="Whether this clears the bar as it stands")
    reason: str = Field(description="One sentence: the main driver of the verdict")
    instructions: str = Field(
        default="", description="What to change; empty when the verdict is accept"
    )
    rubric_verdicts: list[RubricVerdict] = Field(
        default_factory=list, description="One entry per candidate criterion"
    )


Reply = TypeVar("Reply", bound=BaseModel)


def parse_reply(model: type[Reply], raw: str, agent_name: str) -> Reply:
    """Read an agent's reply as the model it was constrained to emit.

    Args:
        model: The schema the reply must validate against.
        raw: The model's reply, verbatim.
        agent_name: Named in the error, so a failure says which agent misbehaved.

    Raises:
        MalformedAgentOutput: If the reply does not validate.
    """
    try:
        return model.model_validate_json(raw)
    except ValidationError as invalid:
        msg = f"{agent_name}: reply is not a valid {model.__name__} -- {invalid}"
        raise MalformedAgentOutput(msg) from invalid


def spoken_only(messages: list[dict]) -> list[dict]:
    """The same messages with each reply's wrapper unwrapped to its text.

    Keeps the history an ordinary chat template: what an agent said stays, the
    reasoning it said it under does not, and `tool_calls` are untouched -- a
    model that cannot see the calls it made cannot follow up on their results.

    A message whose content is not a `Draft` is left alone: a corrective prompt
    and a tool result are part of the turn too, and neither is a reply.

    Args:
        messages: The slice one turn appended to an agent's history.
    """
    unwrapped = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "assistant" or not content:
            unwrapped.append(message)
            continue
        try:
            spoken = Draft.model_validate_json(content).message
        except ValidationError:
            spoken = content
        unwrapped.append(message | {"content": spoken})
    return unwrapped


@dataclass(frozen=True)
class Attempt:
    """One draft and what its judge made of it.

    Kept for every attempt, accepted or not. The feedback on a rejected draft
    does not go back to the model beyond the retry it prompted, but it is the
    record of why a turn came out the way it did -- and the material for a
    preference pair, if this ever trains on more than the accepted turns.
    """

    draft: Draft
    reflection: Reflection | None = None

    @property
    def accepted(self) -> bool:
        """An unjudged draft stands: nothing gated it."""
        return self.reflection is None or self.reflection.accepted

    def as_json(self) -> dict:
        record = {"content": self.draft.message, "reasoning": self.draft.reasoning}
        if self.reflection is None:
            return record
        return record | self.reflection.model_dump()


@dataclass(frozen=True)
class GeneratedTurn:
    """One turn and every attempt it took, the last of which is the one kept.

    `messages` is the whole slice the turn appended to the agent's history: the
    incoming message, each draft, each piece of judge feedback, and any tool
    calls and results along the way. The runner's conversation holds the clean
    version; this is the working record behind it.
    """

    attempts: list[Attempt]
    messages: list[dict]

    @property
    def kept(self) -> Attempt:
        """The attempt that ended the turn, whether it passed or ran out of budget."""
        return self.attempts[-1]

    def as_json(self) -> dict:
        return self.kept.as_json() | {
            "attempts": len(self.attempts),
            "messages": self.messages,
            "rejected": [attempt.as_json() for attempt in self.attempts[:-1]],
        }


@dataclass(frozen=True)
class RunConfig:
    """What every agent in a run shares. Set once, in `main`."""

    model: str
    provider: ModelProvider
    toolset: list[Tool] = field(default_factory=list)


@dataclass
class Env:
    """A participant that proposes a turn, has it reflected on, and revises until
    it passes or the attempt budget runs out.

    An `Env` with no judge accepts its first draft, which is what makes the same
    class serve a judged talker and an unjudged one.
    """

    reply_model: ClassVar[type[BaseModel]] = Draft
    """The schema this agent's replies are constrained to at the provider."""

    name: str
    system: str
    model: str
    provider: ModelProvider
    toolset: list[Tool] = field(default_factory=list)
    judge: JudgeEnv | None = None
    max_attempts: int = MAX_ATTEMPTS

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            msg = f"{self.name}: max_attempts must be at least 1, got {self.max_attempts}"
            raise ValueError(msg)
        self.reset()

    @classmethod
    def for_prompt(cls, task: Task, key: PromptKey, config: RunConfig, **overrides: Any) -> Self:
        """Build the agent a task file describes under `key`.

        Args:
            task: The loaded task file.
            key: Which of the five prompts to take.
            config: The model and provider every agent in the run shares.
            overrides: Extra `Env` fields, e.g. a `judge` or a `toolset`.
        """
        return cls(
            name=str(key),
            system=task.prompts[key],
            model=config.model,
            provider=config.provider,
            **overrides,
        )

    def reset(self) -> None:
        """Begin a fresh session, discarding any previous history."""
        self.agent = Agent(
            name=self.name,
            system_prompt=self.system,
            llm=LLM(
                model=self.model,
                provider=self.provider,
                tools={tool.name: tool for tool in self.toolset},
                reply_model=self.reply_model,
            ),
        )
        self._turns: list[dict] = []
        if self.judge is not None:
            self.judge.reset()

    def reflect(self, draft: Draft, transcript: str) -> Reflection | None:
        """This agent's judge on a proposed turn, or `None` if nothing gates it.

        Args:
            draft: The turn being proposed.
            transcript: The conversation so far, as the judge should read it.
        """
        if self.judge is None:
            return None
        return self.judge.rule(JUDGE_REQUEST.format(transcript=transcript, draft=draft.message))

    def step(self, incoming: str, transcript: str = NO_MESSAGE) -> str:
        """Propose a turn, revise while the judge rejects it, keep the last try.

        Rejected drafts and the feedback on them stay in this agent's history:
        an agent that cannot see the correction cannot steer by it, and by the
        third attempt it should know what the first two got wrong. None of it
        reaches the other participant, which is handed the accepted message and
        nothing else.

        Args:
            incoming: The other party's last message.
            transcript: The conversation so far, for this agent's judge.

        Raises:
            MalformedAgentOutput: If every attempt came back off-schema.
        """
        mark = self.agent.checkpoint()
        prompt = incoming
        attempts: list[Attempt] = []

        for attempt_number in range(1, self.max_attempts + 1):
            is_last = attempt_number == self.max_attempts
            try:
                draft = parse_reply(Draft, self.agent.step(prompt), self.name)
            except MalformedAgentOutput:
                # An off-schema reply is a bad draft, not a dead session:
                # resample it like any other rejected attempt.
                if is_last:
                    raise
                prompt = MALFORMED_FEEDBACK
                continue

            attempts.append(Attempt(draft, self.reflect(draft, transcript)))
            if is_last or attempts[-1].accepted:
                return self.keep(mark, attempts)
            prompt = JUDGE_FEEDBACK.format(instructions=attempts[-1].reflection.instructions)

        msg = f"{self.name}: exhausted {self.max_attempts} attempts without returning"
        raise MalformedAgentOutput(msg)

    def keep(self, mark: int, attempts: list[Attempt]) -> str:
        """Close the turn: unwrap the reasoning out of the history, record it all.

        Args:
            mark: Where in the history this turn started.
            attempts: Every draft made this turn, the last of which is kept.
        """
        self.agent.messages[mark:] = spoken_only(self.agent.messages[mark:])
        turn = GeneratedTurn(attempts, self.agent.messages[mark:])
        self._turns.append(turn.as_json())
        return turn.kept.draft.message

    @property
    def total_cost(self) -> float:
        """Spend accrued by this agent and its judge."""
        return self.agent.total_cost + (self.judge.total_cost if self.judge else 0.0)

    @property
    def turns(self) -> list[dict]:
        """The generation record: accepted turns with their verdicts."""
        return self._turns


@dataclass
class UserEnv(Env):
    """The patient.

    Holds no tools -- a patient cannot query an EMR -- and is the only agent that
    knows where it is in the session, because it is the only one to a script.
    It is also the only one that opens: the assistant is never handed an empty
    turn, since the patient always speaks first.
    """

    SESSION_OPENING = "The session has started. Open the conversation."

    total_turns: int = 0

    @classmethod
    def from_task(cls, task: Task, config: RunConfig) -> UserEnv:
        return cls.for_prompt(
            task,
            PromptKey.USER,
            config,
            total_turns=task.total_turns,
            judge=JudgeEnv.from_task(task, PromptKey.USER_JUDGE, config),
        )

    def step(self, incoming: str, transcript: str = NO_MESSAGE) -> str:
        return super().step(self.with_turn_marker(incoming), transcript)

    def with_turn_marker(self, incoming: str) -> str:
        """The assistant's message with this turn's position appended.

        The marker is scaffolding for the patient alone: it lives in this agent's
        own history and never reaches the assistant, which is handed the message
        and nothing else.

        Args:
            incoming: The assistant's last message, empty to open the session.
        """
        said = incoming or self.SESSION_OPENING
        return f"{said}\n\n[Turn {len(self.turns) + 1} of {self.total_turns}]"


class AgentEnv(Env):
    """The assistant under construction. Owns the toolset: the tools are
    advertised to the model, executed by the `Agent`'s own loop, and their calls
    and results stay in the history and in the turn record."""

    @classmethod
    def from_task(cls, task: Task, config: RunConfig) -> AgentEnv:
        return cls.for_prompt(
            task,
            PromptKey.ASSISTANT,
            config,
            toolset=config.toolset,
            judge=JudgeEnv.from_task(task, PromptKey.AGENT_JUDGE, config),
        )


class JudgeEnv(Env):
    """A judge. Scores what it is handed and forgets it, so the tenth review costs
    the same as the first.

    It does not converse, so it never uses the turn loop it inherits.
    """

    reply_model: ClassVar[type[BaseModel]] = Reflection

    @classmethod
    def from_task(cls, task: Task, key: PromptKey, config: RunConfig) -> JudgeEnv | None:
        """The judge under `key`, or `None` if the task file does not define one."""
        if key not in task.prompts:
            return None
        return cls.for_prompt(task, key, config)

    def rule(self, request: str) -> Reflection:
        """Rule on one request, leaving no trace in this judge's history.

        Named for the verb, not the noun: `judge` is already the field every
        talker holds its judge in, and a method of that name on this class would
        be shadowed by the inherited attribute.

        Args:
            request: Everything to rule on, already rendered by the caller.

        Raises:
            MalformedAgentOutput: If the reply is not a valid verdict.
        """
        mark = self.agent.checkpoint()
        try:
            raw = self.agent.step(request)
        finally:
            self.agent.rollback(mark)
        return parse_reply(Reflection, raw, self.name)
