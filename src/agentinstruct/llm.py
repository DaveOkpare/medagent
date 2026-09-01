"""Model access: one wrapper around an OpenAI-compatible endpoint, one Agent
that owns a message history and a running cost, and the transcript formatter the
judges are given.

Every provider this project talks to -- Doubleword, Together, OpenRouter, OpenAI
itself -- speaks the same Chat Completions dialect, so there is one client and a
`Provider` says where to point it and which environment variable holds its key.
The key is passed explicitly rather than left to the SDK's own lookup, which
would otherwise send `OPENAI_API_KEY` to whichever host the base URL names.

An agent that owes structured data -- a judge, whose verdict is a decision and
not prose -- carries the Pydantic model its answers must match, and it reaches
`chat.completions.parse` as a strict JSON schema; the decoded object comes back
on the reply. An agent that owes a sentence carries no schema and its reply is
its text.

Reasoning arrives beside the speech rather than inside it: every provider here
returns a model's private working in its own field, already separated. So a
`Reply` has both, and nothing has to unwrap one out of the other.

An agent runs as many tools as its turn asks for, with no ceiling. A turn that
closes a topic reads the record and then writes back everything it learned, and
a cap tuned for a shorter turn cuts exactly that turn off and loses the answer.
Turns are what a session is budgeted in, and the runner counts those.

No provider on this list returns a cost, so `ChatTurn.cost` is always zero and
the trace's spend metric reads zero with it. The calls are still billed; the
trace simply cannot say by how much until rates are read off a catalog.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any

from openai import OpenAI
from pydantic import BaseModel

from agentinstruct.tools import Tool, ToolContext


NOTHING_SAID = ""

# A session is hundreds of sequential calls, so a single transient 503 or rate
# limit would otherwise discard everything generated so far. The SDK backs off
# between attempts; its own default of 2 is too thin for a run this long.
MAX_RETRIES = 5


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible endpoint and where to find its credentials."""

    name: str
    base_url: str
    key_env: str

    def connect(self) -> OpenAI:
        """A client pointed at this provider.

        Raises:
            RuntimeError: If the environment does not hold this provider's key.
        """
        key = os.environ.get(self.key_env)
        if not key:
            msg = f"{self.name}: {self.key_env} is not set"
            raise RuntimeError(msg)
        return OpenAI(api_key=key, base_url=self.base_url, max_retries=MAX_RETRIES)


DOUBLEWORD = Provider("doubleword", "https://api.doubleword.ai/v1", "DOUBLEWORD_API_KEY")
TOGETHER = Provider("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY")
OPENROUTER = Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")
OPENAI = Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY")


@dataclass(frozen=True)
class Response:
    """What an agent said, what it thought while saying it, and -- where its
    answers are schema-constrained -- the object its text decoded to."""

    message: str
    reasoning: str = ""
    parsed: BaseModel | None = None


@dataclass
class ChatTurn:
    messages: list[dict]
    done: bool
    content: str | None
    cost: float
    reasoning: str = ""
    parsed: BaseModel | None = None


def latest(previous: Response, turn: ChatTurn) -> Response:
    """`previous`, with anything the turn actually said written over it.

    Models routinely answer in the same message as a tool call and then return
    nothing once the result comes back, so each field keeps the last non-empty
    value rather than whatever the final turn happened to carry.

    Args:
        previous: What the agent had said so far this step.
        turn: The turn that just completed.
    """
    return Response(
        message=turn.content or previous.message,
        reasoning=turn.reasoning or previous.reasoning,
        parsed=turn.parsed or previous.parsed,
    )


# Providers disagree on the name. Doubleword returns `reasoning_content`,
# Together returns `reasoning`, and a model that does not reason returns
# neither -- so an empty string here is an ordinary answer, not a failure.
REASONING_FIELDS = ("reasoning_content", "reasoning")


def private_reasoning(message: Any) -> str:
    """A model's own working, under whichever name its provider returned it.

    Args:
        message: The message off a completion.
    """
    for name in REASONING_FIELDS:
        if found := getattr(message, name, None):
            return found
    return ""


def _as_tool_call(call: Any) -> dict:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }


def call_tool(tool: Tool, arguments: str | None, deps: ToolContext | None) -> Any:
    """Run one call, returning any failure as text for the model to read.

    A model that called a tool wrongly should get the chance to correct itself,
    not kill the session.

    Args:
        tool: The tool the model named.
        arguments: The JSON arguments it emitted.
        deps: What the handler is given alongside the model's arguments.
    """
    try:
        tool_args = json.loads(arguments or "{}")
    except json.JSONDecodeError as exc:
        return f"Error: arguments for tool '{tool.name}' are not valid JSON: {exc}"

    return tool(deps, **tool_args)


def run_tools(tool_calls: list, tools: dict[str, Tool], deps: ToolContext | None) -> list[dict]:
    """Every call the model made this step, as the tool-result messages it reads.

    Args:
        tool_calls: The calls off the completion.
        tools: The tools this agent holds, by name.
        deps: What the handlers are given alongside the model's arguments.
    """
    results = []
    for tool_call in tool_calls:
        name = tool_call.function.name
        tool = tools.get(name)
        if tool is None:
            result = f"Error: unknown tool '{name}'. Available tools: {', '.join(tools) or 'none'}."
        else:
            result = call_tool(tool, tool_call.function.arguments, deps)
        if not isinstance(result, str):
            result = json.dumps(result)
        results.append(
            {"tool_call_id": tool_call.id, "role": "tool", "name": name, "content": result}
        )
    return results


class ToolsWithSchema(ValueError):
    """An agent cannot both hold tools and answer in a constrained shape.

    Measured across four models on two providers: given a `response_format`,
    every one of them stopped calling tools and wrote the tool's name, or a
    sentence about the call it was going to make, into the reply instead. The
    SDK will not send the two together without strict tool schemas either, and
    strict schemas stop gpt-oss-120b calling tools at all. So the combination is
    refused here rather than half-working in a run nobody is watching.
    """


@dataclass
class LLM:
    """One model, the tools it may call, and the schema its answers must match."""

    model: str
    provider: Provider
    response_model: type[BaseModel] | None = None
    _client: OpenAI | None = field(default=None, init=False, repr=False)

    @property
    def client(self) -> OpenAI:
        """The provider's client, built on first use so that constructing an
        `LLM` never reaches for a credential a test does not have."""
        if self._client is None:
            self._client = self.provider.connect()
        return self._client

    @property
    def model_name(self) -> str:
        """How this model is identified in a trace, provider included: two runs
        of the same model on different hosts are not the same arm."""
        return f"{self.provider.name}/{self.model}"

    def complete(self, messages: list[dict], tools: list[Tool]) -> Any:
        """One completion, constrained to `response_model` where there is one.

        `parse` is the call that accepts a Pydantic model: it sends the schema
        with `strict` set, so the provider rejects a reply of the wrong shape
        rather than returning one.

        Args:
            messages: The conversation so far, oldest first.
            tools: The tools to advertise, which the caller owns.

        Raises:
            ToolsWithSchema: If the caller holds both tools and a schema.
        """
        if tools and self.response_model is not None:
            msg = f"{self.model_name}: an agent with tools cannot also be given a response model"
            raise ToolsWithSchema(msg)

        arguments: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            arguments["tools"] = [tool.to_openai() for tool in tools]
        if self.response_model is None:
            return self.client.chat.completions.create(**arguments)
        return self.client.chat.completions.parse(response_format=self.response_model, **arguments)

    def chat(self, messages: list[dict], tools: list[Tool], deps: ToolContext | None) -> ChatTurn:
        """One exchange with the model, running whatever it called before returning.

        The tools and their dependencies belong to the caller rather than to this
        object: one model can serve agents holding different tools, and a handler
        reaches one session's scratchpad through `deps`.

        Args:
            messages: The conversation so far, oldest first.
            tools: The tools this agent may call.
            deps: What the handlers are given alongside the model's arguments.
        """
        response = self.complete(messages, tools)
        message = response.choices[0].message
        # No provider here reports one, and a rate nobody has checked is worse
        # than an obvious zero.
        cost = 0.0
        reasoning = private_reasoning(message)
        parsed = getattr(message, "parsed", None)

        assistant: dict[str, Any] = {"role": "assistant", "content": message.content}
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            return ChatTurn(
                messages=[assistant],
                done=True,
                content=message.content,
                cost=cost,
                reasoning=reasoning,
                parsed=parsed,
            )

        assistant["tool_calls"] = [_as_tool_call(call) for call in tool_calls]
        results = run_tools(tool_calls, {tool.name: tool for tool in tools}, deps)
        return ChatTurn(
            messages=[assistant, *results],
            done=False,
            content=None,
            cost=cost,
            reasoning=reasoning,
            parsed=parsed,
        )


@dataclass
class Agent:
    """A system prompt, a message history, and a running bill.

    Rejection sampling needs to undo a turn that failed review, so the history
    is explicitly checkpointable. Cost is deliberately *not* rolled back: a
    rejected draft still cost money to generate.
    """

    name: str
    system_prompt: str
    llm: LLM
    tools: list[Tool] = field(default_factory=list)
    deps: ToolContext | None = None
    messages: list[dict] = field(default_factory=list)
    total_cost: float = 0.0

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{"role": "system", "content": self.system_prompt}]

    def checkpoint(self) -> int:
        return len(self.messages)

    def note(self, content: str) -> None:
        """Add to the history without asking for a reply.

        A segment boundary arrives this way: the patient is told what the next
        stretch of the conversation is about, and speaks to it on its own next
        turn rather than answering the briefing itself.

        Args:
            content: What to put in the history.
        """
        self.messages.append({"role": "user", "content": content})

    def rollback(self, mark: int) -> None:
        del self.messages[mark:]

    def step(self, content: str) -> Response:
        """Answer, running as many tools as the turn asks for.

        Nothing caps the tool loop. A turn ends when the model stops calling and
        answers, and a step count is only a measure of how much work the turn
        needed -- not a reason to cut the turn off partway and lose the answer.
        Session length is counted in conversation turns, by the runner, and that
        is the only budget there is.

        Args:
            content: The other party's message, or a judge's feedback.
        """
        self.messages.append({"role": "user", "content": content})
        spoken = Response(message="")
        while True:
            turn = self.llm.chat(self.messages, self.tools, self.deps)
            self.messages.extend(turn.messages)
            self.total_cost += turn.cost
            spoken = latest(spoken, turn)
            if turn.done:
                return spoken


def format_transcript(messages: list[dict]) -> str:
    """Render the canonical conversation for a judge, oldest first.

    Labels are absolute because the runner's conversation is absolute: `user` is
    always the patient and `assistant` always the AI, whichever agent is reading.
    """
    labels = {"user": "Patient", "assistant": "Assistant"}
    return "\n".join(
        f"{labels.get(m['role'], m['role'].capitalize())}: {m['content']}"
        for m in messages
        if m.get("role") != "system" and m.get("content")
    )


def tool_activity(messages: list[dict]) -> list[dict]:
    """Every tool call in a slice of agent history, with the result it returned.

    A call and its result arrive as two separate messages joined by an id. They
    are paired back up here because a judge scoring tool use needs to read them
    together, and because a call whose result is missing is itself a finding.

    Args:
        messages: A slice of an agent's history, oldest first.
    """
    results = {
        message["tool_call_id"]: message.get("content")
        for message in messages
        if message.get("role") == "tool"
    }
    return [
        {
            "name": call["function"]["name"],
            "arguments": call["function"]["arguments"],
            "result": results.get(call["id"]),
        }
        for message in messages
        for call in message.get("tool_calls") or []
    ]


def assistant_turn_lines(turn: dict) -> list[str]:
    """One assistant turn as the judges read it: what it thought, what it called,
    what it said.

    Args:
        turn: One entry of `AgentEnv.turns`, as `GeneratedTurn.as_json` wrote it.
    """
    lines = []
    if reasoning := turn.get("reasoning"):
        lines.append(f"Assistant reasoning: {reasoning}")
    for call in tool_activity(turn.get("messages") or []):
        lines.append(f"Assistant tool call: {call['name']}({call['arguments']})")
        lines.append(f"Assistant tool result ({call['name']}): {call['result']}")
    lines.append(f"Assistant: {turn.get('content', NOTHING_SAID)}")
    return lines


def format_judge_transcript(patient_turns: list[dict], assistant_turns: list[dict]) -> str:
    """The conversation with the assistant's working shown, oldest first.

    The judges are asked about tool use and about the reasoning behind an answer,
    neither of which survives into the clean conversation `format_transcript`
    renders. Both survive in the turn records, so this builds from those instead.

    This output is for judges only. The patient must never read the assistant's
    private reasoning, so it goes nowhere near the runner's conversation.

    Args:
        patient_turns: `UserEnv.turns`, oldest first.
        assistant_turns: `AgentEnv.turns`, oldest first.
    """
    lines: list[str] = []
    for patient, assistant in zip_longest(patient_turns, assistant_turns):
        if patient is not None:
            lines.append(f"Patient: {patient.get('content', NOTHING_SAID)}")
        if assistant is not None:
            lines.extend(assistant_turn_lines(assistant))
    return "\n".join(lines)
