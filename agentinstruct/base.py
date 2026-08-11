import abc
from typing import Any


class BaseEnvironment(abc.ABC):
    """Unified Deep Interface for all interactive environments (Agent & User Simulators)."""
    metadata: dict[str, Any] = {}

    @abc.abstractmethod
    def reset(self, instruction: str | None = None) -> str:
        """Reset environment state and return initial greeting/observation."""
        raise NotImplementedError

    @abc.abstractmethod
    def step(self, content: str) -> str:
        """Execute a single interaction turn and return the response."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_total_cost(self) -> float:
        """Return total financial cost accrued by LLM calls in this environment."""
        raise NotImplementedError


