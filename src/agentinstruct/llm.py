"""Model access: one wrapper around litellm, one Agent that owns a message
history and a running cost, and the transcript formatter the judges are given.

Replies are shape-constrained at the provider rather than salvaged here: an
`LLM` carries the Pydantic model its answers must match and passes it as
`response_format`, so both Together and OpenAI decode against the schema. What
comes back still gets validated -- a constraint is not a guarantee -- but
nothing has to guess where a JSON object starts.

Folds in the old utils.py -- the enum naming a provider, the value a call
returns, and the call itself are one layer and belong in one module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from litellm import completion
from pydantic import BaseModel

from agentinstruct.tools import Tool


MAX_TOOL_STEPS = 10

# A session is hundreds of sequential calls, so a single transient 503 or rate
# limit would otherwise discard everything generated so far. litellm backs off
# between attempts and only retries what is worth retrying.
MAX_RETRIES = 5


class ModelProvider(str, Enum):
    OPENAI = "openai"
    TOGETHER = "together_ai"
    OPENROUTER = "openrouter"


@dataclass
class ChatTurn:
    messages: list[dict]
    done: bool
    content: str | None
    cost: float


def _response_cost(response: Any) -> float:
    """litellm reports spend on a private attribute that is absent for some providers."""
    hidden_params = getattr(response, "_hidden_params", None) or {}
    return hidden_params.get("response_cost") or 0.0


def _as_tool_call(call: Any) -> dict:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }


class ToolStepsExhausted(RuntimeError):
    """An agent kept calling tools past its budget. Previously `Agent.step`
    returned None here, which flowed on as a message with content=None."""


@dataclass
class LLM:
    """One model, the tools it may call, and the schema its answers must match."""

    model: str
    provider: ModelProvider
    tools: dict[str, Tool] = field(default_factory=dict)
    reply_model: type[BaseModel] | None = None

    @property
    def model_name(self) -> str:
        return f"{self.provider.value}/{self.model}"

    @property
    def tool_schemas(self) -> list[dict]:
        return [tool.to_openai() for tool in self.tools.values()]

    def call_tool(self, name: str, arguments: str | None) -> Any:
        """Tool failures come back as text for the model to read rather than as
        exceptions -- a model that called a tool wrongly should get the chance to
        correct itself, not kill the session."""
        tool = self.tools.get(name)
        if tool is None:
            available = ", ".join(self.tools) or "none"
            return f"Error: unknown tool '{name}'. Available tools: {available}."

        try:
            tool_args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Error: arguments for tool '{name}' are not valid JSON: {exc}"

        return tool(**tool_args)

    def run_tools(self, tool_calls: list) -> list[dict]:
        results = []
        for tool_call in tool_calls:
            name = tool_call.function.name
            result = self.call_tool(name, tool_call.function.arguments)
            if not isinstance(result, str):
                result = json.dumps(result)
            results.append(
                {"tool_call_id": tool_call.id, "role": "tool", "name": name, "content": result}
            )
        return results

    def chat(self, messages: list[dict]) -> ChatTurn:
        response = completion(
            model=self.model_name,
            messages=messages,
            tools=self.tool_schemas or None,
            response_format=self.reply_model,
            num_retries=MAX_RETRIES,
        )
        message = response.choices[0].message
        cost = _response_cost(response)

        assistant: dict[str, Any] = {"role": "assistant", "content": message.content}
        tool_calls = getattr(message, "tool_calls", None)

        if not tool_calls:
            return ChatTurn(messages=[assistant], done=True, content=message.content, cost=cost)

        assistant["tool_calls"] = [_as_tool_call(call) for call in tool_calls]
        results = self.run_tools(tool_calls)
        return ChatTurn(messages=[assistant, *results], done=False, content=None, cost=cost)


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
    messages: list[dict] = field(default_factory=list)
    total_cost: float = 0.0

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{"role": "system", "content": self.system_prompt}]

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, mark: int) -> None:
        del self.messages[mark:]

    def step(self, content: str) -> str:
        self.messages.append({"role": "user", "content": content})
        answer = ""
        for _ in range(MAX_TOOL_STEPS):
            turn = self.llm.chat(self.messages)
            self.messages.extend(turn.messages)
            self.total_cost += turn.cost
            # Models routinely answer in the same message as a tool call, then
            # return nothing once the result comes back. Keep the last thing said.
            answer = turn.content or answer
            if turn.done:
                return answer
        raise ToolStepsExhausted(f"{self.name}: still calling tools after {MAX_TOOL_STEPS} steps")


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
