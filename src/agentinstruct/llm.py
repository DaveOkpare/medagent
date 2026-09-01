"""Provider access, chat records, and domain-free transcript rendering."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel

from agentinstruct.tools import Tool

MAX_RETRIES = 5
NOTHING_SAID = ""


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible endpoint and its credential location."""

    name: str
    base_url: str
    key_env: str

    def connect(self) -> OpenAI:
        """Create a client only after its required credential is available.

        Raises:
            RuntimeError: If the provider's credential environment variable is unset.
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
    """What an agent said, reasoned, and optionally decoded as structured data."""

    message: str
    reasoning: str = ""
    parsed: BaseModel | None = None


class ToolsWithSchema(ValueError):
    """A provider request combined tools with a schema-constrained response."""


class CompletionClient(Protocol):
    """The provider operation an agent needs, including test doubles."""

    def complete(
        self,
        messages: list[dict],
        tools: list[Tool],
        response_format: type[BaseModel] | None,
    ) -> Any:
        """Return an OpenAI-compatible completion envelope."""


def private_reasoning(message: Any) -> str:
    """Return provider-private reasoning under either supported field name.

    Args:
        message: Completion message returned by an OpenAI-compatible provider.
    """
    return getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""


def as_history(message: Any) -> dict[str, Any]:
    """Convert a provider reply to the history representation the next call reads.

    Args:
        message: Completion message returned by an OpenAI-compatible provider.
    """
    history: dict[str, Any] = {"role": "assistant", "content": message.content}
    calls = getattr(message, "tool_calls", None)
    if calls:
        history["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in calls
        ]
    return history


@dataclass
class LLM:
    """One model and how it is sampled, independent of agent role."""

    model: str
    provider: Provider
    temperature: float | None = None
    max_tokens: int | None = None
    _client: OpenAI | None = field(default=None, init=False, repr=False)

    @property
    def client(self) -> OpenAI:
        """Return the lazily created provider client."""
        if self._client is None:
            self._client = self.provider.connect()
        return self._client

    @property
    def model_name(self) -> str:
        """Return a trace-readable provider-qualified model identifier."""
        return f"{self.provider.name}/{self.model}"

    def complete(
        self,
        messages: list[dict],
        tools: list[Tool],
        response_format: type[BaseModel] | None,
    ) -> Any:
        """Return one provider completion for the supplied conversation.

        Args:
            messages: Conversation history, oldest first.
            tools: Actions the requesting agent may invoke.
            response_format: Optional Pydantic type expected from the reply.

        Raises:
            ToolsWithSchema: If a caller combines tools and a schema response.
        """
        if tools and response_format is not None:
            msg = f"{self.model_name}: an agent with tools cannot use a response format"
            raise ToolsWithSchema(msg)
        arguments: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            arguments["tools"] = [tool.to_openai() for tool in tools]
        if self.temperature is not None:
            arguments["temperature"] = self.temperature
        if self.max_tokens is not None:
            arguments["max_tokens"] = self.max_tokens
        if response_format is None:
            return self.client.chat.completions.create(**arguments)
        return self.client.chat.completions.parse(response_format=response_format, **arguments)


@dataclass
class ChatHistory:
    """One agent's message record, including reversible draft history."""

    messages: list[dict] = field(default_factory=list)
    cost: float = 0.0

    def add(self, *messages: dict) -> None:
        """Append messages in the supplied order.

        Args:
            messages: History entries to append.
        """
        self.messages.extend(messages)

    def checkpoint(self) -> int:
        """Return a mark that can later be rolled back or sliced from."""
        return len(self.messages)

    def rollback(self, mark: int) -> None:
        """Discard messages written after a previous checkpoint.

        Args:
            mark: Checkpoint returned by `checkpoint`.
        """
        del self.messages[mark:]

    def since(self, mark: int) -> list[dict]:
        """Return messages appended after a previous checkpoint.

        Args:
            mark: Checkpoint returned by `checkpoint`.
        """
        return self.messages[mark:]


def format_transcript(messages: list[dict]) -> str:
    """Render the clean conversation with labels derived from message roles.

    Args:
        messages: Canonical user and assistant messages, oldest first.
    """
    labels = {"user": "User", "assistant": "Assistant"}
    return "\n".join(
        f"{labels.get(message['role'], message['role'].capitalize())}: {message['content']}"
        for message in messages
        if message.get("role") != "system" and message.get("content")
    )


def _tool_activity(messages: list[dict]) -> list[dict[str, str | None]]:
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


def _assistant_turn_lines(turn: dict) -> list[str]:
    lines = []
    if reasoning := turn.get("reasoning"):
        lines.append(f"Assistant reasoning: {reasoning}")
    for call in _tool_activity(turn.get("messages") or []):
        lines.append(f"Assistant tool call: {call['name']}({call['arguments']})")
        lines.append(f"Assistant tool result ({call['name']}): {call['result']}")
    lines.append(f"Assistant: {turn.get('content', NOTHING_SAID)}")
    return lines


def format_judge_transcript(user_turns: list[dict], assistant_turns: list[dict]) -> str:
    """Render the conversation and responder working for judges only.

    Args:
        user_turns: Scripted participant turn records, oldest first.
        assistant_turns: Responding participant turn records, oldest first.
    """
    lines: list[str] = []
    for user, assistant in zip_longest(user_turns, assistant_turns):
        if user is not None:
            lines.append(f"User: {user.get('content', NOTHING_SAID)}")
        if assistant is not None:
            lines.extend(_assistant_turn_lines(assistant))
    return "\n".join(lines)
