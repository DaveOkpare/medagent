"""The live cast and script for one domain-free simulated session."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from agentinstruct.agents import NOT_APPLICABLE
from agentinstruct.attachments import Media

BRIEF_HEADING = "BRIEF FOR THIS SEGMENT (rule on the behavior it describes, never on its wording):"
RUBRIC_HEADING = "RUBRIC FOR THIS SEGMENT (rule on these by id, as well as the standing criteria):"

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
        media: Files the scripted participant could send while this segment runs. It is told how they
            look and how to send them, never their names.
        user_judge_brief: The paragraphs of the segment's brief the scripted participant's judge rules
            with; empty for a brief with none.
        assistant_judge_brief: The same for the responding participant's judge.
        user_judge_rubric: The segment's own criteria for the scripted participant, as its judge reads
            them; empty for a segment with none.
        assistant_judge_rubric: The same for the responding participant's judge.
    """

    segment_id: str
    estimated_turns: int
    details: str
    context: dict[str, str] = field(default_factory=dict)
    facts: dict[str, str] = field(default_factory=dict)
    media: tuple[Media, ...] = ()
    user_judge_brief: str = ""
    assistant_judge_brief: str = ""
    user_judge_rubric: str = ""
    assistant_judge_rubric: str = ""

    @property
    def summary(self) -> str:
        """Render domain-owned judge context without interpreting it."""
        return " | ".join(f"{name.replace('_', ' ')}: {value}" for name, value in self.context.items())

    def context_for(self, brief: str, rubric: str = "") -> str:
        """The context one judge rules with: the decided facts, its paragraphs of the brief and its criteria.

        Args:
            brief: The judge's own view of the brief, such as `user_judge_brief`.
            rubric: The segment's criteria for that judge, such as `user_judge_rubric`.

        Returns:
            The facts, the headed brief and the headed criteria, whichever exist, or `N/A` where none does.
        """
        parts = [self.summary] if self.summary else []
        if brief:
            parts.append(f"{BRIEF_HEADING}\n{brief}")
        if rubric:
            parts.append(f"{RUBRIC_HEADING}\n{rubric}")
        return "\n\n".join(parts) or NOT_APPLICABLE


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
        max_linked_visit: The highest event index among the visits the session is about, or 0 for none:
            of the visits dated the session's own day, those up to it are shown and the rest are not.
        upload: Hands one of a segment's `media` to the service the responder's tools read and returns
            its attachment id. Required where any segment has media.

    Raises:
        ValueError: If no segments are supplied, or a segment has media and there is no way to upload it.
    """

    seed_id: str
    segments: list[Segment]
    user: Agent
    assistant: Agent
    judge: JudgeAgent | None = None
    days_ago: float | None = None
    max_linked_visit: int = 0
    upload: Callable[[Media], str] | None = None

    def __post_init__(self) -> None:
        if not self.segments:
            msg = f"{self.seed_id}: task describes no segments"
            raise ValueError(msg)
        if self.upload is None and any(segment.media for segment in self.segments):
            msg = f"{self.seed_id}: a segment has media to send and the task cannot upload it"
            raise ValueError(msg)

    @property
    def planned_turns(self) -> int:
        """Return the session length derived from the segment caps."""
        return sum(segment.estimated_turns for segment in self.segments)
