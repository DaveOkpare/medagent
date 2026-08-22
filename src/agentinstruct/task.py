"""One generation run's inputs, read from a JSON file.

A task file is fully rendered: every prompt in it is a finished system prompt,
and nothing else. There is no per-turn template and no segment plan -- whatever
an agent needs to know about how the session should go is written into its
system prompt by `build_tasks.py` before the run starts.

That split is the point: the runtime path stays readable and testable against a
fixture file, and the expensive, data-bound rendering happens once, offline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class PromptKey(StrEnum):
    """The five agents a task file can describe.

    The three judges are optional. Without `USER_JUDGE` or `AGENT_JUDGE` its
    talker accepts every draft; without `TRACE_JUDGE` the session is accepted on
    its turns alone.
    """

    USER = "user"
    ASSISTANT = "assistant"
    USER_JUDGE = "user_judge"
    AGENT_JUDGE = "agent_judge"
    TRACE_JUDGE = "trace_judge"


@dataclass(frozen=True)
class Task:
    """Everything one session needs: who is talking, and how long for."""

    seed_id: str
    total_turns: int
    prompts: dict[str, str]

    @classmethod
    def load(cls, path: str | Path) -> Task:
        """Read a task file written by `build_tasks.py`.

        Args:
            path: The JSON file to read.

        Raises:
            KeyError: If the file omits a required field.
            ValueError: If it describes neither of the two talkers.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        task = cls(
            seed_id=raw["seed_id"],
            total_turns=raw["total_turns"],
            prompts=raw["prompts"],
        )
        task.require_talkers()
        return task

    def require_talkers(self) -> None:
        """Both talkers are mandatory; a session with one of them is not a session.

        Raises:
            ValueError: If either talker's prompt is missing.
        """
        missing = [key for key in (PromptKey.USER, PromptKey.ASSISTANT) if key not in self.prompts]
        if missing:
            msg = f"{self.seed_id}: task file has no prompt for {', '.join(missing)}"
            raise ValueError(msg)
