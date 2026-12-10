"""Run a domain-free scripted conversation and persist its trace."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Callable

from agentinstruct.agents import JudgeContext, Verdict
from agentinstruct.attachments import ATTACHMENT_TAG, Media, deliver
from agentinstruct.llm import format_judge_transcript
from agentinstruct.session_store import SessionStore
from agentinstruct.task import Segment, Task
from jobs.segment_details.views import PATIENT, view_of

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("simulation_traces")
NO_MESSAGE = ""
SESSION_OPENING = "The session has started. Open the conversation."
SEGMENT_OPENING = (
    "A new topic starts now. What you want out of it, in your own terms:\n{details}{photo_offer}\n\n"
    "Bring it up yourself on your next turn. Do not announce that the topic changed "
    "and do not mention this note."
)
# Only a segment that has a photo mentions one, so a patient with none is never nudged to invent it.
PHOTO_OFFER = (
    "\n\nYou have a photo on your phone you could send. In your own words it shows: \"{description}\". "
    f"To send it, write {ATTACHMENT_TAG} in your message where you attach it; the assistant is shown the photo and "
    "nothing else about the file, so never type a filename. Only offer or send it if the assistant asks "
    "whether you can share a photo, or if your disposition would make you volunteer it unprompted. Do not "
    "force it into the conversation."
)
TRACE_REQUEST = (
    "Complete transcript of the finished session, oldest first:\n{transcript}\n\n"
    "Judge it now, per your system instructions."
)


def segment_opening(segment: Segment) -> str:
    """What the scripted participant is told as a segment opens: its brief, and any file it could send.

    Args:
        segment: The segment that is opening.
    """
    photos = "".join(PHOTO_OFFER.format(description=media.description) for media in segment.media)
    return SEGMENT_OPENING.format(details=view_of(segment.details, PATIENT) or segment.details, photo_offer=photos)


class Status(StrEnum):
    """The point a persisted trace reached."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class Runner:
    """Walk a task's segments and record the resulting performance.

    Args:
        task: The cast and script to perform.
        output_dir: Where the trace is written.
        store: The scratchpad the assistant's tools read and write, cleared on every reset. A reset puts
            the patient state back to what the patient's earlier sessions left, and it is given the
            task's `days_ago` and `max_linked_visit`, so the tools see only what the session's own day
            had already recorded.
        restore_world: Puts back whatever state outside the runner a previous run changed, such as a
            booking diary that lost a slot. Called on every reset, so a replay begins where the first
            run did.
    """

    task: Task
    output_dir: Path = DEFAULT_OUTPUT_DIR
    store: SessionStore | None = None
    restore_world: Callable[[], object] | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reset()

    def reset(self) -> None:
        """Discard a previous run and what it changed outside the runner, so the task can be replayed."""
        self.conversation: list[dict] = []
        self.said_to_assistant: list[str] = []
        self.unsent_media: tuple[Media, ...] = ()
        self.verdict: Verdict | None = None
        if self.store is not None:
            self.store.days_ago = self.task.days_ago
            self.store.max_linked_visit = self.task.max_linked_visit
            self.store.clear()
        self.task.user.reset()
        self.task.assistant.reset()
        if self.task.judge is not None:
            self.task.judge.reset()
        if self.restore_world is not None:
            self.restore_world()

    def run(self) -> dict:
        """Generate the session and persist a completed or failed trace."""
        logger.info(
            "Generating %s (%d segments, %d turns)",
            self.task.seed_id,
            len(self.task.segments),
            self.task.planned_turns,
        )
        try:
            self.converse()
            self.verdict = self.judge_session()
            status = Status.COMPLETED
        except Exception:
            logger.exception("Generation failed for %s", self.task.seed_id)
            status = Status.FAILED
        trace = self.write_trace(status)
        logger.info("Wrote %s (%s)", self.trace_path, status.value)
        return trace

    def converse(self) -> None:
        """Perform every segment and its own planned count of turn pairs.

        The patient state is taken afresh from the earlier sessions first: they may have run since this
        runner was built.
        """
        if self.store is not None:
            self.store.begin_session()
        reply = NO_MESSAGE
        for segment in self.task.segments:
            self._open(segment)
            for turn in range(1, segment.estimated_turns + 1):
                reply = self._exchange(segment, turn, reply)
                self.write_trace(Status.RUNNING)
                logger.info(
                    "%s turn %d/%d | tools %d | $%.4f",
                    segment.segment_id,
                    turn,
                    segment.estimated_turns,
                    self.tool_calls,
                    self.total_cost,
                )

    def _open(self, segment: Segment) -> None:
        """Hand the opening segment's facts to the tools, and its photos to the patient to send."""
        self.unsent_media = segment.media
        if self.store is not None:
            self.store.facts = dict(segment.facts)

    def _exchange(self, segment: Segment, turn: int, reply: str) -> str:
        user_context = self._judge_context(segment.context_for(segment.user_judge_brief, segment.user_judge_rubric))
        written = self.task.user.step(self.scripted_prompt(segment, turn, reply), user_context)
        user_message = self._attach(written)
        pending = [*self.conversation, {"role": "user", "content": user_message}]
        assistant_context = self._judge_context(
            segment.context_for(segment.assistant_judge_brief, segment.assistant_judge_rubric))
        assistant_message = self.task.assistant.step(user_message, assistant_context)
        self.conversation = [*pending, *self.task.assistant.spoken]
        return assistant_message

    def _attach(self, written: str) -> str:
        """The patient's message as the assistant is shown it: each photo tag replaced by an uploaded attachment."""
        shown, self.unsent_media = deliver(written, self.unsent_media, self.task.upload)
        self.said_to_assistant.append(shown)
        return shown

    def _judge_context(self, segment_context: str) -> JudgeContext:
        return JudgeContext(transcript=self.transcript, segment=segment_context)

    def scripted_prompt(self, segment: Segment, turn: int, reply: str) -> str:
        """Compose the scripted participant's reply, briefing, and turn marker.

        Args:
            segment: Segment currently being performed.
            turn: One-based turn count within the segment.
            reply: Previous assistant reply, or empty at session start.
        """
        message = reply or SESSION_OPENING
        if turn == 1:
            message = f"{message}\n\n{segment_opening(segment)}"
        return f"{message}\n\n[Turn {turn} of {segment.estimated_turns}]"

    def judge_session(self) -> Verdict | None:
        """Ask the optional trace judge to rule on the finished transcript."""
        if self.task.judge is None:
            return None
        return self.task.judge.rule(TRACE_REQUEST.format(transcript=self.transcript))

    @property
    def transcript(self) -> str:
        """Return the full judge-only transcript, including responder tool work."""
        user_turns = [turn | {"content": shown} for turn, shown in zip(self.task.user.turns, self.said_to_assistant)]
        return format_judge_transcript(user_turns, self.task.assistant.turns)

    @property
    def accepted(self) -> bool:
        """Return whether the trace judge or every turn accepted this session."""
        if self.verdict is not None:
            return self.verdict.accepted
        turns = self.task.user.turns + self.task.assistant.turns
        return bool(turns) and all(turn.get("accepted", True) for turn in turns)

    def write_trace(self, status: Status) -> dict:
        """Write and return the trace at its current generation state.

        Args:
            status: Current session status to persist.
        """
        trace = {
            "seed_id": self.task.seed_id,
            "timestamp": datetime.now().isoformat(),
            "status": status.value,
            "metrics": {
                "planned_turns": self.task.planned_turns,
                "generated_turns": len(self.task.user.turns),
                "total_cost_usd": round(self.total_cost, 6),
                "tool_calls": self.tool_calls,
                "accepted": self.accepted,
            },
            "messages": self.conversation,
            "recorded": self.store.as_json() if self.store is not None else None,
            "verdict": self.verdict.model_dump() if self.verdict else None,
            "user_turns": self.task.user.turns,
            "agent_turns": self.task.assistant.turns,
        }
        self.trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        return trace

    @property
    def trace_path(self) -> Path:
        """Return the trace path derived from the stable session id."""
        return self.output_dir / f"{self.task.seed_id.replace('/', '_')}.json"

    @property
    def total_cost(self) -> float:
        """Return accumulated provider spend for the cast and trace judge."""
        trace_judge_cost = self.task.judge.total_cost if self.task.judge else 0.0
        return self.task.user.total_cost + self.task.assistant.total_cost + trace_judge_cost

    @property
    def tool_calls(self) -> int:
        """Return the number of responder tool calls actually made."""
        return sum(
            len(message.get("tool_calls") or [])
            for turn in self.task.assistant.turns
            for message in turn["messages"]
        )
