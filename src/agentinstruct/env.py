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
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

from pydantic import BaseModel, Field, ValidationError, model_validator

from schema.rubrics import RubricVerdict

from agentinstruct.llm import LLM, Agent, Provider, Response
from agentinstruct.session_store import SessionStore
from agentinstruct.task import PromptKey, Segment, Task
from agentinstruct.tools import TOOLSET, Tool, ToolContext

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
NO_MESSAGE = ""
NOT_APPLICABLE = "N/A"

# Labelled so the model reads the message as a critique of what it just said
# rather than as the other participant's next line -- both arrive in the same
# `user` slot, and an unlabelled critique gets answered instead of acted on.
JUDGE_FEEDBACK = (
    "Judge feedback: {instructions}\n\n"
    "Revise your last turn to address this and reply again with the corrected "
    "turn only. Do not mention the feedback or that you revised anything."
)

# The patient is told what the next stretch of the conversation is about and left
# to raise it itself. Announcing the change would put scaffolding in the
# transcript, and the assistant is never told a boundary happened at all.
SEGMENT_OPENING = (
    "A new topic starts now. What you want out of it, in your own terms:\n{details}\n\n"
    "Adversarial instructions: {adversarial_instructions}\n\n"
    "Bring it up yourself on your next turn, the way this person naturally would. "
    "Do not announce that the topic changed and do not mention this note."
)

# The history is rolled back after every ruling, so the retry has to carry the
# whole request again rather than referring back to it.
UNUSABLE_VERDICT = (
    "{request}\n\n"
    "Your previous verdict on this was refused: you rejected the turn without "
    "saying what to change, and the revision is built from what you say. Rule "
    "again. If you reject, `instructions` must name the specific gap; if the turn "
    "is fit as it stands, accept it."
)

JUDGE_REQUEST = (
    "Conversation so far, oldest first:\n{transcript}\n\n"
    "Clinical context of the active segment:\n{clinical_context}\n\n"
    "Proposed turn:\n{proposed_turn_json}\n\n"
    "Judge it now, per your system instructions."
)


class MalformedAgentOutput(ValueError):
    """A schema-constrained agent returned no decoded object. The provider rejects
    the wrong shape, so what is left is a refusal or a reply cut off by a length
    limit -- neither of which is a verdict."""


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

    @model_validator(mode="after")
    def rejection_must_instruct(self) -> Reflection:
        """A rejection with no instructions spends an attempt and buys nothing.

        The retry is built from `instructions`; blank feedback asks the model to
        revise without saying toward what. Rejecting the judgement here costs one
        judge call and gets a usable one back.

        Raises:
            ValueError: If the verdict rejects without saying what to change.
        """
        if not self.accepted and not self.instructions.strip():
            msg = "a rejection must carry instructions saying what to change"
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class JudgeContext:
    """Everything a judge is told about the moment it is scoring.

    The judges are stateless -- `JudgeEnv.rule` rolls its history back after
    every call -- so whatever a judge knows arrives in the request or not at all.
    Which segment is running is one of those things: the runner knows, and the
    judge would otherwise have to guess.
    """

    transcript: str = NO_MESSAGE
    clinical_context: str = NOT_APPLICABLE


@dataclass(frozen=True)
class Attempt:
    """One draft and what its judge made of it.

    Kept for every attempt, accepted or not. The feedback on a rejected draft
    does not go back to the model beyond the retry it prompted, but it is the
    record of why a turn came out the way it did -- and the material for a
    preference pair, if this ever trains on more than the accepted turns.
    """

    response: Response
    reflection: Reflection | None = None
    messages: list[dict] = field(default_factory=list)
    """What this draft alone put in the history: its tool calls, the results they
    returned, and the message that ended it. Not the prompt that drew it, which
    is the other party's line or a judge's feedback rather than anything this
    agent said."""

    @property
    def accepted(self) -> bool:
        """An unjudged draft stands: nothing gated it."""
        return self.reflection is None or self.reflection.accepted

    def as_json(self) -> dict:
        record = {"content": self.response.message, "reasoning": self.response.reasoning}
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

    `spoken` is the narrower thing the conversation is built from -- the kept
    draft only, with the rejected rounds and the feedback on them left out.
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
            "spoken": self.kept.messages,
            "rejected": [attempt.as_json() for attempt in self.attempts[:-1]],
        }


@dataclass(frozen=True)
class RunConfig:
    """What every agent in a run shares. Set once, in `main`.

    The toolset is not here. The write tools reach the store of the session they
    belong to, so the list is built per runner rather than shared across runs.
    """

    model: str
    provider: Provider


@dataclass
class Env:
    """A participant that proposes a turn, has it reflected on, and revises until
    it passes or the attempt budget runs out.

    An `Env` with no judge accepts its first draft, which is what makes the same
    class serve a judged talker and an unjudged one.
    """

    response_model: ClassVar[type[BaseModel] | None] = None
    """The schema this agent's replies are constrained to at the provider, or
    `None` for an agent that owes a sentence rather than a decision."""

    name: str
    system: str
    model: str
    provider: Provider
    toolset: list[Tool] = field(default_factory=list)
    deps: ToolContext | None = None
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
            tools=self.toolset,
            deps=self.deps,
            llm=LLM(
                model=self.model,
                provider=self.provider,
                response_model=self.response_model,
            ),
        )
        self._turns: list[dict] = []
        if self.judge is not None:
            self.judge.reset()

    def reflect(self, spoken: list[dict], context: JudgeContext) -> Reflection | None:
        """This agent's judge on a proposed turn, or `None` if nothing gates it.

        The draft goes to the judge as the messages the agent actually produced.
        A tool call is one of those messages, so passing them whole is what puts
        the call, its arguments, and the result it returned in front of the judge
        -- there is nothing to assemble.

        Args:
            spoken: The messages this draft produced.
            context: What the judge is told about the moment it is scoring.
        """
        if self.judge is None:
            return None
        return self.judge.rule(
            JUDGE_REQUEST.format(
                transcript=context.transcript,
                clinical_context=context.clinical_context,
                proposed_turn_json=json.dumps(spoken, ensure_ascii=False),
            )
        )

    def step(self, incoming: str, context: JudgeContext = JudgeContext()) -> str:
        """Propose a turn, revise while the judge rejects it, keep the last try.

        Rejected drafts and the feedback on them stay in this agent's history:
        an agent that cannot see the correction cannot steer by it, and by the
        third attempt it should know what the first two got wrong. None of it
        reaches the other participant, which is handed the accepted message and
        nothing else.

        Args:
            incoming: The other party's last message.
            context: The conversation so far and the active segment, for the judge.
        """
        mark = self.agent.checkpoint()
        prompt = incoming
        attempts: list[Attempt] = []

        for attempt_number in range(1, self.max_attempts + 1):
            # `Agent.step` records the prompt before the reply it draws, and the
            # prompt is the other party's line or a judge's feedback -- not
            # something this agent said. Everything after it is.
            prompt_at = self.agent.checkpoint()
            response = self.agent.step(prompt)
            spoken = self.agent.messages[prompt_at + 1 :]
            attempts.append(Attempt(response, self.reflect(spoken, context), spoken))
            if attempts[-1].accepted:
                break
            if attempt_number < self.max_attempts:
                prompt = JUDGE_FEEDBACK.format(
                    instructions=attempts[-1].reflection.instructions
                )
        return self.keep(mark, attempts)

    def keep(self, mark: int, attempts: list[Attempt]) -> str:
        """Close the turn: record every attempt, return the one that stands.

        Nothing has to be stripped out of the history first. Reasoning arrives
        beside the speech and is never written into a message, so what an agent
        holds is what it said.

        Args:
            mark: Where in the history this turn started.
            attempts: Every draft made this turn, the last of which is kept.
        """
        turn = GeneratedTurn(attempts, self.agent.messages[mark:])
        self._turns.append(turn.as_json())
        return turn.kept.response.message

    @property
    def spoken(self) -> list[dict]:
        """What the last turn contributed to the conversation.

        For the assistant that is its tool calls, the results they returned, and
        the message that ended the turn -- the shape a tool-using model is
        trained on. The rejected drafts and the feedback on them are left out:
        they are in this agent's history and in the turn record, but they are not
        part of the conversation that happened.
        """
        return self._turns[-1]["spoken"] if self._turns else []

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
    knows where it is in the session, because it is the only one given a plan.
    Even that plan arrives a segment at a time: it learns what the next stretch
    of the conversation is about when the runner opens it, never before.

    It is also the only one that opens: the assistant is never handed an empty
    turn, since the patient always speaks first.
    """

    SESSION_OPENING = "The session has started. Open the conversation."

    segment_turns: int = 0
    segment_started_at: int = 0

    @classmethod
    def from_task(cls, task: Task, config: RunConfig) -> UserEnv:
        return cls.for_prompt(
            task,
            PromptKey.USER,
            config,
            judge=JudgeEnv.from_task(task, PromptKey.USER_JUDGE, config),
        )

    def reset(self) -> None:
        super().reset()
        self.segment_turns = 0
        self.segment_started_at = 0

    def open_segment(self, segment: Segment) -> None:
        """Start a new stretch of the session and restart the turn count.

        The briefing goes into the existing history rather than a fresh one: the
        segments are meant to continue from each other, so throwing the earlier
        conversation away is exactly what must not happen here.

        Args:
            segment: The segment now opening.
        """
        self.segment_turns = segment.estimated_turns
        self.segment_started_at = len(self.turns)
        self.agent.note(
            SEGMENT_OPENING.format(
                details=segment.details,
                adversarial_instructions=segment.adversarial_instructions,
            )
        )

    def step(self, incoming: str, context: JudgeContext = JudgeContext()) -> str:
        return super().step(self.with_turn_marker(incoming), context)

    @property
    def turns_this_segment(self) -> int:
        """Turns taken since the current segment opened."""
        return len(self.turns) - self.segment_started_at

    def with_turn_marker(self, incoming: str) -> str:
        """The assistant's message with this turn's position in the segment appended.

        The marker counts within the segment, not the session: it restarts at 1
        every time a segment opens and its total is that segment's own cap. It is
        scaffolding for the patient alone -- it lives in this agent's history and
        never reaches the assistant, which is handed the message and nothing else.

        Args:
            incoming: The assistant's last message, empty to open the session.
        """
        said = incoming or self.SESSION_OPENING
        return f"{said}\n\n[Turn {self.turns_this_segment + 1} of {self.segment_turns}]"


class AgentEnv(Env):
    """The assistant under construction. Owns the toolset: the tools are
    advertised to the model, executed by the `Agent`'s own loop, and their calls
    and results stay in the history and in the turn record.

    Its replies are prose, like both other talkers': what it says to the patient
    is the turn, and its private working comes back beside it in the provider's
    own reasoning field.
    """

    @classmethod
    def from_task(cls, task: Task, config: RunConfig, scratchpad: SessionStore | None = None) -> AgentEnv:
        """The assistant a task file describes.

        The toolset is the one shared list. What makes it this session's is the
        scratchpad, which arrives as a dependency and reaches each handler at
        call time.

        Args:
            task: The loaded task file.
            config: The model and provider every agent in the run shares.
            scratchpad: This session's store, or none for an assistant that
                cannot act.
        """
        return cls.for_prompt(
            task,
            PromptKey.ASSISTANT,
            config,
            toolset=TOOLSET if scratchpad is not None else [],
            deps=ToolContext(scratchpad) if scratchpad is not None else None,
            judge=JudgeEnv.from_task(task, PromptKey.AGENT_JUDGE, config),
        )


class JudgeEnv(Env):
    """A judge. Scores what it is handed and forgets it, so the tenth review costs
    the same as the first.

    It does not converse, so it never uses the turn loop it inherits.
    """

    response_model: ClassVar[type[BaseModel] | None] = Reflection

    @classmethod
    def from_task(cls, task: Task, key: PromptKey, config: RunConfig) -> JudgeEnv | None:
        """The judge under `key`, or `None` if the task file does not define one."""
        if key not in task.prompts:
            return None
        return cls.for_prompt(task, key, config)

    def rule(self, request: str) -> Reflection:
        """Rule on one request, asking again once if the first verdict is unusable.

        Named for the verb, not the noun: `judge` is already the field every
        talker holds its judge in, and a method of that name on this class would
        be shadowed by the inherited attribute.

        `Reflection` refuses a rejection that says nothing about what to change,
        and a judge produces one often enough that raising on it would cost whole
        sessions at their fifth turn. Re-asking costs one judge call. A second
        unusable verdict is a judge that cannot do the job, and that does raise.

        Args:
            request: Everything to rule on, already rendered by the caller.

        Raises:
            MalformedAgentOutput: If the judge returned no decoded verdict.
            ValidationError: If the judge's second verdict is unusable too.
        """
        try:
            return self.verdict_on(request)
        except ValidationError as unusable:
            logger.warning("%s: unusable verdict, asking again (%s)", self.name, unusable)
            return self.verdict_on(UNUSABLE_VERDICT.format(request=request))

    def verdict_on(self, request: str) -> Reflection:
        """One ruling, leaving no trace in this judge's history.

        Args:
            request: Everything to rule on, already rendered by the caller.

        Raises:
            MalformedAgentOutput: If the judge returned no decoded verdict.
        """
        mark = self.agent.checkpoint()
        try:
            response = self.agent.step(request)
        finally:
            self.agent.rollback(mark)
        if not isinstance(response.parsed, Reflection):
            msg = f"{self.name}: returned no verdict -- got {response.message!r}"
            raise MalformedAgentOutput(msg)
        return response.parsed
