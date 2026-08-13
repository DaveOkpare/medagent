from dataclasses import dataclass
from enum import Enum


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