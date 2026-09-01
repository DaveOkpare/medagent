"""Runs one session: walks its segments, alternating the two talkers for as long
as each segment's own turn cap allows, scores the finished transcript, and writes
it to disk.

The runner owns the turn counting because the runner is the simulator. The task
file carries no session-wide total: session length is the sum of the segment caps
and is computed from them.

One runner per task. It owns the canonical conversation -- the accepted turns
only, with the assistant's tool calls and their results in the order they
happened -- and passes each talker only the other's last message. Each talker
keeps its own chat history from there. What the conversation leaves out is the
scaffolding: the rejected drafts, the feedback that rejected them, the segment
briefings, the turn markers, and the assistant's private reasoning. The judges
read a fuller rendering built from the turn records instead.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from agentinstruct.env import (
    NOT_APPLICABLE,
    AgentEnv,
    JudgeContext,
    JudgeEnv,
    Reflection,
    RunConfig,
    UserEnv,
)
from agentinstruct.llm import format_judge_transcript
from agentinstruct.session_store import SessionStore
from agentinstruct.task import PromptKey, Segment, Task

logger = logging.getLogger(__name__)

NO_MESSAGE = ""
DEFAULT_OUTPUT_DIR = Path("simulation_traces")

TRACE_REQUEST = (
    "Complete transcript of the finished session, oldest first:\n{transcript}\n\n"
    "Judge it now, per your system instructions."
)


class Status(StrEnum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class Runner:
    """Owns the alternation, the conversation, and the trace file. Knows nothing
    about how either participant produces a turn, or whether either is judged."""

    task: Task
    user: UserEnv
    assistant: AgentEnv
    judge: JudgeEnv | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    store: SessionStore = field(default_factory=SessionStore)
    segment: Segment | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reset()

    def reset(self) -> None:
        """Discard any previous session. A freshly built runner is already reset;
        this is for the caller who wants to run the same task twice."""
        self.conversation: list[dict] = []
        self.verdict: Reflection | None = None
        self.segment = None
        self.store.clear()
        self.user.reset()
        self.assistant.reset()
        if self.judge is not None:
            self.judge.reset()

    @classmethod
    def from_task(
        cls, task: Task, config: RunConfig, output_dir: Path | str = DEFAULT_OUTPUT_DIR
    ) -> Runner:
        """Build every agent a task file describes and wire them together.

        Args:
            task: The loaded task file.
            config: The model, provider, and toolset the run shares.
            output_dir: Where the trace is written.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        store = SessionStore.for_session(task.seed_id, output_dir)
        return cls(
            task=task,
            user=UserEnv.from_task(task, config),
            assistant=AgentEnv.from_task(task, config, store),
            judge=JudgeEnv.from_task(task, PromptKey.TRACE_JUDGE, config),
            output_dir=output_dir,
            store=store,
        )

    def run(self) -> dict:
        """Generate the session and write its trace, whether or not it finished."""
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
        """Work through the segments in order. The session ends when they run out."""
        assistant_message = NO_MESSAGE
        for segment in self.task.segments:
            assistant_message = self.run_segment(segment, assistant_message)

    def run_segment(self, segment: Segment, assistant_message: str) -> str:
        """One segment, run up to its own turn cap. Returns the last reply.

        Persists after every exchange. A session is hundreds of sequential calls,
        so a crash, an outage, or a kill must cost one turn rather than every turn
        generated so far.

        Args:
            segment: The segment to run.
            assistant_message: The previous reply, or empty to open the session.
        """
        self.segment = segment
        self.user.open_segment(segment)
        for turn_index in range(1, segment.estimated_turns + 1):
            assistant_message = self.exchange(assistant_message)
            self.write_trace(Status.RUNNING)
            logger.info(
                "%s turn %d/%d | tools %d | $%.4f",
                segment.segment_id,
                turn_index,
                segment.estimated_turns,
                self.tool_calls,
                self.total_cost,
            )
        return assistant_message

    def exchange(self, assistant_message: str) -> str:
        """One patient turn and the reply it draws. Returns the reply.

        The conversation only ever grows by a complete pair. A session that dies
        between the two calls must not leave a patient turn nothing answered:
        that is a broken training example, not a short one.

        The assistant's side of the pair is every message its kept draft
        produced, not only the last one: a model learning to use tools has to see
        the call and the result it acted on, in the order they happened.

        Args:
            assistant_message: The previous reply, or empty to open the session.
        """
        patient_message = self.user.step(assistant_message, self.judge_context())
        pending = [*self.conversation, {"role": "user", "content": patient_message}]

        response = self.assistant.step(patient_message, self.judge_context())
        self.conversation = [*pending, *self.assistant.spoken]
        return response

    def judge_session(self) -> Reflection | None:
        """Score the finished conversation, if the task defines a trace judge."""
        if self.judge is None:
            return None
        return self.judge.rule(TRACE_REQUEST.format(transcript=self.transcript))

    def judge_context(self) -> JudgeContext:
        """What every judge is told about the moment it is scoring.

        The active segment belongs here rather than in a judge's system prompt:
        the runner knows which one is running and the judge would otherwise have
        to work it out for itself.
        """
        active = self.segment.clinical_summary if self.segment else NOT_APPLICABLE
        return JudgeContext(transcript=self.transcript, clinical_context=active)

    @property
    def transcript(self) -> str:
        """The conversation as the judges read it: everything that was said, plus
        the assistant's reasoning and tool use, which the judges score and the
        clean conversation does not keep."""
        return format_judge_transcript(self.user.turns, self.assistant.turns)

    @property
    def accepted(self) -> bool:
        """Whether this session is fit for SFT.

        The trace judge decides when there is one. Without it, fall back to every
        turn having cleared its own judge -- one failed turn taints the exchange
        it sits in.
        """
        if self.verdict is not None:
            return self.verdict.accepted
        turns = self.user.turns + self.assistant.turns
        return bool(turns) and all(turn.get("accepted", True) for turn in turns)

    def write_trace(self, status: Status) -> dict:
        """Write the trace as it stands and return it.

        Args:
            status: Where the session got to. `RUNNING` marks an interim write.
        """
        trace = {
            "seed_id": self.task.seed_id,
            "timestamp": datetime.now().isoformat(),
            "status": status.value,
            "metrics": {
                "planned_turns": self.task.planned_turns,
                "generated_turns": len(self.user.turns),
                "total_cost_usd": round(self.total_cost, 6),
                "tool_calls": self.tool_calls,
                "accepted": self.accepted,
            },
            "messages": self.conversation,
            "recorded": self.store.as_json(),
            "verdict": self.verdict.model_dump() if self.verdict else None,
            "user_turns": self.user.turns,
            "agent_turns": self.assistant.turns,
        }
        self.trace_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return trace

    @property
    def trace_path(self) -> Path:
        return self.output_dir / f"{self.task.seed_id.replace('/', '_')}.json"

    @property
    def total_cost(self) -> float:
        judged = self.judge.total_cost if self.judge else 0.0
        return self.user.total_cost + self.assistant.total_cost + judged

    @property
    def tool_calls(self) -> int:
        """How many tools the assistant has actually invoked -- the check against
        a model that narrates a tool call instead of making one."""
        return sum(
            len(message.get("tool_calls") or [])
            for turn in self.assistant.turns
            for message in turn["messages"]
        )
