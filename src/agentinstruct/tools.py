"""The generic schema-and-handler pair used by tool-calling agents."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    """One model-visible action and the handler that implements it.

    Args:
        name: Unique tool name advertised to the model.
        description: Model-facing explanation of the action.
        params: Loose OpenAI function parameter declarations.
        handler: Callable receiving this run's dependencies before tool arguments.
    """

    name: str
    description: str
    params: list[dict[str, Any]]
    handler: Callable[..., Any]

    def to_openai(self) -> dict[str, Any]:
        """Return this tool as a loose OpenAI function-calling declaration."""
        properties = {
            param["name"]: {
                "type": param.get("type", "string"),
                "description": param.get("description", ""),
            }
            for param in self.params
        }
        required = [param["name"] for param in self.params if param.get("required", False)]
        parameters: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            parameters["required"] = required
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def __call__(self, deps: Any, arguments: str | None) -> str:
        """Run a model request, returning every failure as model-readable text.

        Args:
            deps: Domain-owned dependencies for this run.
            arguments: Raw JSON arguments emitted by the model.
        """
        try:
            parsed = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Error: arguments for tool '{self.name}' are not valid JSON: {exc}"
        if not isinstance(parsed, dict):
            return f"Error: arguments for tool '{self.name}' must be a JSON object."
        try:
            result = self.handler(deps, **parsed)
        except Exception as exc:
            return f"Error executing tool '{self.name}': {type(exc).__name__}: {exc}"
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, ensure_ascii=False)
        except TypeError as exc:
            return f"Error serializing result for tool '{self.name}': {exc}"
