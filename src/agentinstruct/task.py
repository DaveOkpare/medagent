"""The live cast and script for one domain-free simulated session."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentinstruct.agents import Agent, JudgeAgent


@dataclass(frozen=True)
class Segment:
    """One stretch of a session, released only when it opens.

    Args:
        segment_id: The domain's identifier for this stretch.
        estimated_turns: The number of turn pairs to generate in this stretch.
        details: Briefing material for the scripted participant.
        context: Domain-owned facts rendered for judges while this segment runs.
        facts: Domain-owned facts the tools resolve while this segment runs, which no participant is
            shown: what the harness knows and the assistant cannot, such as a booking reference.
    """

    segment_id: str
    estimated_turns: int
    details: str
    context: dict[str, str] = field(default_factory=dict)
    facts: dict[str, str] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        """Render domain-owned judge context without interpreting it."""
        return " | ".join(f"{name.replace('_', ' ')}: {value}" for name, value in self.context.items())


@dataclass(frozen=True)
class Task:
    """Everything needed to perform one session: a cast and a script.

    Args:
        seed_id: Stable identifier carried into the trace.
        segments: The ordered script to perform.
        user: The participant who opens every exchange.
        assistant: The participant who responds to each user turn.
        judge: Optional judge for the completed session.
        days_ago: How many days before the dataset's "now" the session takes place, which the tools
            forward so that no record dated after the session is shown; `None` for no cut.

    Raises:
        ValueError: If no segments are supplied.
    """

    seed_id: str
    segments: list[Segment]
    user: Agent
    assistant: Agent
    judge: JudgeAgent | None = None
    days_ago: float | None = None

    def __post_init__(self) -> None:
        if not self.segments:
            msg = f"{self.seed_id}: task describes no segments"
            raise ValueError(msg)

    @property
    def planned_turns(self) -> int:
        """Return the session length derived from the segment caps."""
        return sum(segment.estimated_turns for segment in self.segments)
