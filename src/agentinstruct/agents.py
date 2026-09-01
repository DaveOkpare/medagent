"""Conversation participants, judged retries, and tool-calling turns."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError, model_validator

from agentinstruct.llm import ChatHistory, CompletionClient, Response, as_history, private_reasoning
from agentinstruct.tools import Tool

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
NO_MESSAGE = ""
NOT_APPLICABLE = "N/A"
JUDGE_FEEDBACK = (
    "Judge feedback: {instructions}\n\n"
    "Revise your last turn to address this and reply again with the corrected "
    "turn only. Do not mention the feedback or that you revised anything."
)
UNUSABLE_VERDICT = (
    "{request}\n\n"
    "Your previous verdict was refused because it rejected the turn without "
    "saying what to change. Rule again. If you reject, `instructions` must name "
    "the specific gap; otherwise accept the turn."
)
JUDGE_REQUEST = (
    "Conversation so far, oldest first:\n{transcript}\n\n"
    "Context of the active segment:\n{segment}\n\n"
    "Proposed turn:\n{proposed_turn_json}\n\n"
    "Judge it now, per your system instructions."
)


class MalformedAgentOutput(ValueError):
    """A schema-constrained agent replied without a decoded object."""


class Verdict(BaseModel):
    """The two facts a judging loop needs from any domain's judge."""

    accepted: bool
    instructions: str = ""

    @model_validator(mode="after")
    def rejection_must_instruct(self) -> Verdict:
        """Reject verdicts that cannot tell a speaker how to revise.

        Raises:
            ValueError: If a rejected verdict has blank instructions.
        """
        if not self.accepted and not self.instructions.strip():
            msg = "a rejection must carry instructions saying what to change"
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class JudgeContext:
    """Facts a stateless judge needs for one ruling."""

    transcript: str = NO_MESSAGE
    segment: str = NOT_APPLICABLE


@dataclass(frozen=True)
class Attempt:
    """One draft, its ruling, and the messages generated for that draft."""

    response: Response
    verdict: Verdict | None = None
    messages: list[dict] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        """Return whether this draft stands without another revision."""
        return self.verdict is None or self.verdict.accepted

    def as_json(self) -> dict:
        """Return the trace representation for this draft."""
        record = {"content": self.response.message, "reasoning": self.response.reasoning}
        return record if self.verdict is None else record | self.verdict.model_dump()


@dataclass(frozen=True)
class GeneratedTurn:
    """All draft attempts that produced one kept participant turn."""

    attempts: list[Attempt]
    messages: list[dict]

    @property
    def kept(self) -> Attempt:
        """Return the last draft, whether it passed or exhausted the budget."""
        return self.attempts[-1]

    def as_json(self) -> dict:
        """Return the full working record and clean spoken slice for a turn."""
        return self.kept.as_json() | {
            "attempts": len(self.attempts),
            "messages": self.messages,
            "spoken": self.kept.messages,
            "rejected": [attempt.as_json() for attempt in self.attempts[:-1]],
        }


@dataclass
class Agent:
    """A participant that can generate, use tools, and revise against a judge."""

    name: str
    system: str
    llm: CompletionClient
    tools: list[Tool] = field(default_factory=list)
    deps: Any = None
    judge: JudgeAgent | None = None
    max_attempts: int = MAX_ATTEMPTS
    response_format: type[BaseModel] | None = None
    chat_history: ChatHistory = field(default_factory=ChatHistory)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Begin a fresh session with only this participant's system prompt.

        Raises:
            ValueError: If the participant cannot make at least one attempt.
        """
        if self.max_attempts < 1:
            msg = f"{self.name}: max_attempts must be at least 1, got {self.max_attempts}"
            raise ValueError(msg)
        self.chat_history = ChatHistory(messages=[{"role": "system", "content": self.system}])
        self._turns: list[dict] = []
        if self.judge is not None:
            self.judge.reset()

    def invoke(self, prompt: str) -> Response:
        """Answer one prompt, running tools until the model supplies an answer.

        Args:
            prompt: The incoming participant message or judge feedback.
        """
        self.chat_history.add({"role": "user", "content": prompt})
        response = Response(message=NO_MESSAGE)
        tools_by_name = {tool.name: tool for tool in self.tools}
        while True:
            completion = self.llm.complete(
                self.chat_history.messages,
                self.tools,
                self.response_format,
            )
            message = completion.choices[0].message
            self.chat_history.add(as_history(message))
            response = self._latest_response(response, message)
            calls = getattr(message, "tool_calls", None)
            if not calls:
                return response
            self.chat_history.add(*self._tool_results(calls, tools_by_name))

    def _latest_response(self, previous: Response, message: Any) -> Response:
        return Response(
            message=message.content or previous.message,
            reasoning=private_reasoning(message) or previous.reasoning,
            parsed=getattr(message, "parsed", None) or previous.parsed,
        )

    def _tool_results(self, calls: list, tools_by_name: dict[str, Tool]) -> list[dict]:
        return [self._tool_result(call, tools_by_name) for call in calls]

    def _tool_result(self, call: Any, tools_by_name: dict[str, Tool]) -> dict:
        name = call.function.name
        tool = tools_by_name.get(name)
        if tool is None:
            result = f"Error: unknown tool '{name}'. Available tools: {', '.join(tools_by_name) or 'none'}."
        else:
            result = tool(self.deps, call.function.arguments)
        return {"tool_call_id": call.id, "role": "tool", "name": name, "content": result}

    def reflect(self, spoken: list[dict], context: JudgeContext) -> Verdict | None:
        """Ask this participant's judge to rule on a proposed draft.

        Args:
            spoken: Messages produced by the draft, including tool activity.
            context: Conversation and active-segment facts the judge needs.
        """
        if self.judge is None:
            return None
        return self.judge.rule(
            JUDGE_REQUEST.format(
                transcript=context.transcript,
                segment=context.segment,
                proposed_turn_json=json.dumps(spoken, ensure_ascii=False),
            )
        )

    def step(self, incoming: str, context: JudgeContext = JudgeContext()) -> str:
        """Generate a turn, revising it while its judge rejects the draft.

        Args:
            incoming: The other participant's last reply or segment scaffolding.
            context: The facts the judge needs while scoring this turn.
        """
        mark = self.chat_history.checkpoint()
        prompt = incoming
        attempts: list[Attempt] = []
        for attempt_number in range(1, self.max_attempts + 1):
            prompt_mark = self.chat_history.checkpoint()
            response = self.invoke(prompt)
            spoken = self.chat_history.since(prompt_mark + 1)
            attempts.append(Attempt(response, self.reflect(spoken, context), spoken))
            if attempts[-1].accepted:
                break
            if attempt_number < self.max_attempts:
                verdict = attempts[-1].verdict
                if verdict is None:
                    msg = f"{self.name}: rejected attempt has no verdict"
                    raise RuntimeError(msg)
                prompt = JUDGE_FEEDBACK.format(instructions=verdict.instructions)
        return self.keep(mark, attempts)

    def keep(self, mark: int, attempts: list[Attempt]) -> str:
        """Record every draft and return the last message that the other agent hears.

        Args:
            mark: Checkpoint from before this turn began.
            attempts: Every draft made for this turn.
        """
        generated = GeneratedTurn(attempts, self.chat_history.since(mark))
        self._turns.append(generated.as_json())
        return generated.kept.response.message

    @property
    def spoken(self) -> list[dict]:
        """Return the kept draft's messages for the canonical conversation."""
        return self._turns[-1]["spoken"] if self._turns else []

    @property
    def turns(self) -> list[dict]:
        """Return the complete generation record for this participant."""
        return self._turns

    @property
    def total_cost(self) -> float:
        """Return provider spend accumulated by this agent and its judge."""
        judged = self.judge.total_cost if self.judge else 0.0
        return self.chat_history.cost + judged


@dataclass
class JudgeAgent(Agent):
    """A stateless judging participant with a caller-selected verdict subtype."""

    def __post_init__(self) -> None:
        if self.response_format is None:
            self.response_format = Verdict
        if not issubclass(self.response_format, Verdict):
            msg = f"{self.name}: judge response_format must extend Verdict"
            raise TypeError(msg)
        super().__post_init__()

    def rule(self, request: str) -> Verdict:
        """Rule once, retrying a rejection that cannot guide a revision.

        Args:
            request: Fully rendered transcript, context, and proposed turn.

        Raises:
            ValidationError: If the second verdict is unusable.
        """
        try:
            return self.verdict_on(request)
        except ValidationError as unusable:
            logger.warning("%s: unusable verdict, asking again (%s)", self.name, unusable)
            return self.verdict_on(UNUSABLE_VERDICT.format(request=request))

    def verdict_on(self, request: str) -> Verdict:
        """Return one ruling without retaining the request in judge history.

        Args:
            request: Fully rendered transcript, context, and proposed turn.

        Raises:
            MalformedAgentOutput: If the response did not decode to a verdict.
        """
        mark = self.chat_history.checkpoint()
        try:
            response = self.invoke(request)
        finally:
            self.chat_history.rollback(mark)
        if not isinstance(response.parsed, Verdict):
            msg = f"{self.name}: returned no verdict -- got {response.message!r}"
            raise MalformedAgentOutput(msg)
        return response.parsed
