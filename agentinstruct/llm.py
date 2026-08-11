import json

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

from litellm import completion

from tools import Tool
from utils import ChatTurn, ModelProvider



class LLM:
    def __init__(self, model: str, provider: ModelProvider, tools: dict[str, Tool] | None = None):
        self.tools: dict[str, Tool] = tools or {}
        self.model = model
        self.provider: ModelProvider = provider
    
    @property
    def model_name(self) -> str:
        return f"{self.provider.value}/{self.model}"
    
    @property
    def tool_schemas(self) -> list[dict]:
        return [tool.to_openai() for tool in self.tools.values()]

    def call_tool(self, name: str, arguments: str | None) -> Any:
        tool = self.tools.get(name)
        if tool is None:
            available = ", ".join(self.tools) or "none"
            return f"Error: unknown tool '{name}'. Available tools: {available}."

        try:
            tool_args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Error: arguments for tool '{name}' are not valid JSON: {exc}"

        return tool(**tool_args)

    def chat(self, messages: list[dict]) -> ChatTurn:
        res = completion(model=self.model_name, messages=messages, tools=self.tool_schemas or None)
        msg = res.choices[0].message
        cost = getattr(res, "_hidden_params", None) or {}
        cost = cost.get("response_cost") or 0.0

        assistant = {"role": "assistant", "content": msg.content}
        tool_calls = getattr(msg, "tool_calls", None)

        if tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]

            tool_results = []

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                tool_result = self.call_tool(tool_name, tool_call.function.arguments)

                if not isinstance(tool_result, str):
                    tool_result = json.dumps(tool_result)

                tool_results.append({
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": tool_name,
                        "content": tool_result,
                })

            return ChatTurn(messages=[assistant, *tool_results], done=False, content=None, cost=cost)

        return ChatTurn(messages=[assistant], done=True, content=msg.content, cost=cost)


@dataclass
class Agent:
    name: str
    system_prompt: str
    llm: LLM
    tools: list[Tool] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    total_cost: float = 0.0


    def __post_init__(self):
        if not self.messages:
            self.messages = [{"role": "system", "content": self.system_prompt}]

        if self.tools:
            self.llm.tools = {t.name: t for t in self.tools}

    @contextmanager
    def transaction(self) -> Generator[None, None, None]:
        """Transactional context manager: automatically rolls back message history 
        if an unhandled exception or rejected attempt occurs during a turn."""
        mark = len(self.messages)
        try:
            yield
        except Exception:
            del self.messages[mark:]
            raise

    def step(self, content: str, max_tool_steps: int = 10):
        self.messages.append({"role": "user", "content": content})
        for _ in range(max_tool_steps):
            res = self.llm.chat(self.messages)
            self.messages.extend(res.messages)
            self.total_cost += res.cost
            if res.done:
                return res.content
        return None
    

    @property
    def traces(self):
        return self.messages
    



