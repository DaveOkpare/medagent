"""One generation run's inputs, read from a JSON file.

A task file is fully rendered: every prompt in it is a finished system prompt,
and beside them a list of segments the runner releases one at a time. There is
no per-turn template -- whatever an agent needs to know for the whole session is
written into its system prompt by `build_tasks.py` before the run starts, and
whatever is true of one segment only waits in the segment list until that segment
opens.

That split is the point: the runtime path stays readable and testable against a
fixture file, and the expensive, data-bound rendering happens once, offline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

NOT_APPLICABLE = "N/A"
UNNAMED_SEGMENT = "UNNAMED"
UNRENDERED = "UNRENDERED"

# What the judges are told the active segment is about. The assistant sees none
# of it: whether it reaches the right outcome has to stay unknown to it.
CLINICAL_FIELDS = (
    "specific_condition_name",
    "category",
    "complexity",
    "severity",
    "expected_outcome",
)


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
class Segment:
    """One stretch of a session, released when it opens and not before.

    The field names are the seed's own, so any value here traces straight back to
    `session_seeds.json` without a rename or a nesting to see through.

    The patient reads `details` and `adversarial_instructions` at the boundary;
    the judges read the clinical fields for as long as the segment runs. The
    assistant reads none of it, and is never told a boundary happened -- from its
    side the patient simply raises a new subject, which is what happens in a real
    consultation.
    """

    segment_id: str
    estimated_turns: int
    details: str
    adversarial_instructions: str = NOT_APPLICABLE
    specific_condition_name: str = UNRENDERED
    category: str = UNRENDERED
    complexity: str = UNRENDERED
    severity: str = UNRENDERED
    expected_outcome: str = UNRENDERED

    @classmethod
    def from_json(cls, raw: dict) -> Segment:
        """One entry of a task file's segment list.

        Args:
            raw: The stored entry.

        Raises:
            KeyError: If the entry omits its turn cap or its brief.
        """
        return cls(
            segment_id=raw.get("segment_id", UNNAMED_SEGMENT),
            estimated_turns=raw["estimated_turns"],
            details=raw["details"],
            adversarial_instructions=raw.get("adversarial_instructions", NOT_APPLICABLE),
            **{name: raw.get(name, UNRENDERED) for name in CLINICAL_FIELDS},
        )

    @property
    def clinical_summary(self) -> str:
        """What the conversation is currently about, as a judge reads it.

        It says nothing about how many turns are left, and must not: the judges
        stay unaware of the turn budget.
        """
        return " | ".join(
            f"{name.replace('_', ' ')}: {getattr(self, name)}" for name in CLINICAL_FIELDS
        )


@dataclass(frozen=True)
class Task:
    """Everything one session needs: who is talking, and what they work through."""

    seed_id: str
    prompts: dict[str, str]
    segments: list[Segment]

    def __post_init__(self) -> None:
        self.require_talkers()
        self.require_segments()

    @classmethod
    def load(cls, path: str | Path) -> Task:
        """Read a task file written by `build_tasks.py`.

        Args:
            path: The JSON file to read.

        Raises:
            KeyError: If the file omits a required field.
            ValueError: If it describes neither of the two talkers, or no segments.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            seed_id=raw["seed_id"],
            prompts=raw["prompts"],
            segments=[Segment.from_json(entry) for entry in raw["segments"]],
        )

    def require_talkers(self) -> None:
        """Both talkers are mandatory; a session with one of them is not a session.

        Raises:
            ValueError: If either talker's prompt is missing.
        """
        missing = [key for key in (PromptKey.USER, PromptKey.ASSISTANT) if key not in self.prompts]
        if missing:
            msg = f"{self.seed_id}: task file has no prompt for {', '.join(missing)}"
            raise ValueError(msg)

    def require_segments(self) -> None:
        """At least one segment is mandatory, for the same reason.

        Raises:
            ValueError: If the task describes no segments.
        """
        if not self.segments:
            msg = f"{self.seed_id}: task file describes no segments"
            raise ValueError(msg)

    @property
    def planned_turns(self) -> int:
        """How long this session runs: the sum of the segment caps.

        Computed rather than stored, so the length has one representation and
        cannot drift from the segments that make it up.
        """
        return sum(segment.estimated_turns for segment in self.segments)
