"""Clinical stored-task adapter and command-line task execution."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator

from agentinstruct.attachments import Media
from data.corpus_files import read
from jobs.common.date_offsets import parse_date_offset_days_ago
from jobs.segment_details.views import ASSISTANT_JUDGE, PATIENT_JUDGE, view_of, without_photo_offer
from sandbox.session_clock import session_order

if TYPE_CHECKING:
    from agentinstruct.agents import JudgeAgent
    from agentinstruct.llm import CompletionClient, LLM
    from agentinstruct.runner import Runner
    from agentinstruct.task import Segment

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("simulation_traces")
USER = "user"
ASSISTANT = "assistant"
USER_JUDGE = "user_judge"
AGENT_JUDGE = "agent_judge"
TRACE_JUDGE = "trace_judge"
CLINICAL_FIELDS = (
    "specific_condition_name",
    "category",
    "complexity",
    "severity",
    "expected_outcome",
    "attack_type",
)
# What the harness knows about a segment and the assistant is never told, which its tools resolve.
BOOKING_REFERENCE = "booking_ref"
# One draft per turn, so the score is the model's own: a judge that sends a rejected draft back for
# revision (the way the data-generation loop uses it) would be coaching the model it grades.
SCORED_ATTEMPTS = 1
SEGMENT_FACTS = (BOOKING_REFERENCE,)
# A segment's own criteria, per judged side, as the task file carries them.
SEGMENT_RUBRICS = "rubrics"
# What of a segment criterion its judge reads: the rest only fills the context it is sent every turn.
JUDGED_FIELDS = ("id", "weight", "phase", "when", "match_criteria")
# The photos a segment's patient could send: the harness holds each file's name, and the patient is
# told only how it looks.
AVAILABLE_MEDIA = "available_media"
# When the session takes place, in the corpus's own "-8 months" convention. A task file without it
# was rendered before the tools were cut at the session's date, and its tools are not cut.
SESSION_DATE_OFFSET = "date_offset"
# The highest event index among the visits any segment of the session links, which says how much of
# the session's own day the chat follows. A task file with a date and without it follows no visit.
SESSION_MAX_LINKED_VISIT = "max_linked_visit"


def segment_from(stored: dict) -> Segment:
    """Convert a clinical stored segment into the core segment representation.

    Args:
        stored: One raw segment entry from a clinical task file.
    """
    from agentinstruct.task import Segment

    brief = stored["details"]
    return Segment(
        segment_id=stored["segment_id"],
        estimated_turns=stored["estimated_turns"],
        details=without_photo_offer(brief),
        context={name: stored[name] for name in CLINICAL_FIELDS if name in stored},
        facts={name: stored[name] for name in SEGMENT_FACTS if name in stored},
        media=tuple(Media(name=photo["filename"], description=photo["patient_facing_description"])
                    for photo in stored.get(AVAILABLE_MEDIA) or []),
        user_judge_brief=view_of(brief, PATIENT_JUDGE),
        assistant_judge_brief=view_of(brief, ASSISTANT_JUDGE),
        user_judge_rubric=rubric_for_judge(stored, "user_agent"),
        assistant_judge_rubric=rubric_for_judge(stored, "ai_agent"),
    )


def rubric_for_judge(stored: dict, side: str) -> str:
    """One side's segment criteria as its judge reads them, and the standing criteria they stand in for.

    Args:
        stored: One raw segment entry from a clinical task file.
        side: `ai_agent` or `user_agent`.

    Returns:
        The criteria as JSON, then the ids of the standing criteria not to rule on; empty for a segment
        with none.
    """
    criteria = (stored.get(SEGMENT_RUBRICS) or {}).get(side)
    if not criteria:
        return ""
    shown = [{name: one[name] for name in JUDGED_FIELDS if one.get(name)} for one in criteria]
    written = json.dumps(shown, ensure_ascii=False)
    replaced = sorted({one["source"] for one in criteria if one.get("source")})
    if replaced:
        written += f"\nThese adapt the standing criteria {', '.join(replaced)}: do not rule on those in this segment."
    return written


def session_days_ago(stored: dict) -> float | None:
    """How many days before today a stored task's session takes place.

    Args:
        stored: One stored task file.

    Returns:
        The days, or `None` for a task file that carries no date, whose tools are then not cut.

    Raises:
        ValueError: If the date is not a "-N unit" offset counting back from today, since a session
            whose date cannot be read must not quietly be run with the whole record in view.
    """
    if SESSION_DATE_OFFSET not in stored:
        return None
    written = stored[SESSION_DATE_OFFSET]
    days = parse_date_offset_days_ago(written)
    if days is None or not written.strip().startswith("-"):
        msg = f"{stored.get('seed_id')}: session date_offset {written!r} is not a '-N unit' offset"
        raise ValueError(msg)
    return days


def _stored(path: Path) -> dict:
    """Read one stored task file, which must hold a JSON object."""
    payload = read(path)
    if not isinstance(payload, dict):
        msg = f"{path}: task file must contain a JSON object"
        raise ValueError(msg)
    return payload


def run_order(stored: dict) -> tuple:
    """Where a stored task falls in a run: by patient, then in the order the patient's sessions were held.

    A patient's sessions share one patient state, each starting from what the earlier ones left, so
    they have to run in the order they were held: by date, and by id within a day. The date decides
    first because 138 patients have a session dated before one with a lower id. A task file with no
    date is ordered by id alone, after the sessions of its patient that have one.

    Args:
        stored: One stored task file.
    """
    patient, _, session_id = stored["seed_id"].partition("/")
    days_ago = session_days_ago(stored)
    return patient, -days_ago if days_ago is not None else float("inf"), session_order(session_id)


def _order_identified(identified: list[tuple[tuple, str, Path]]) -> list[Path]:
    seen_ids: set[str] = set()
    for _, seed_id, _ in identified:
        if seed_id in seen_ids:
            msg = f"duplicate task seed_id selected: {seed_id}"
            raise ValueError(msg)
        seen_ids.add(seed_id)
    return [path for _, _, path in sorted(identified)]


def _ordered_paths(paths: Iterable[Path]) -> list[Path]:
    identified: list[tuple[tuple, str, Path]] = []
    for path in paths:
        if not path.is_file():
            msg = f"{path}: task path is not a file"
            raise ValueError(msg)
        stored = _stored(path)
        identified.append((run_order(stored), stored["seed_id"], path))
    return _order_identified(identified)


def task_paths(task_dirs: Iterable[Path]) -> list[Path]:
    """Select direct JSON task files and order them for a run, as `run_order` does.

    Args:
        task_dirs: Existing directories containing flat task-file collections.

    Raises:
        ValueError: If a path is not a directory or selected ids are duplicated.
    """
    identified: list[tuple[tuple, str, Path]] = []
    for task_dir in task_dirs:
        if not task_dir.is_dir():
            msg = f"{task_dir}: task directory does not exist or is not a directory"
            raise ValueError(msg)
        for path in task_dir.glob("*.json"):
            try:
                stored = _stored(path)
                identified.append((run_order(stored), stored["seed_id"], path))
            except (json.JSONDecodeError, KeyError, OSError, ValueError) as exc:
                logger.error("Skipping malformed clinical task %s: %s", path, exc)
    return _order_identified(identified)


@dataclass(frozen=True)
class Sessions:
    """Shared runtime policy and the adapter from clinical files to runners."""

    talker: CompletionClient
    scorer: CompletionClient
    output_dir: Path = DEFAULT_OUTPUT_DIR
    max_attempts: int = SCORED_ATTEMPTS

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            msg = f"max_attempts must be at least 1, got {self.max_attempts}"
            raise ValueError(msg)

    def judge_for(self, key: str, prompts: dict[str, str]) -> JudgeAgent | None:
        """Build the optional judge described by one clinical prompt key.

        Args:
            key: Clinical prompt key for the requested judge.
            prompts: Stored clinical prompt map.
        """
        if key not in prompts:
            return None
        from agentinstruct.agents import JudgeAgent
        from clinical.verdict import ClinicalVerdict

        return JudgeAgent(
            name=key,
            system=prompts[key],
            llm=self.scorer,
            response_format=ClinicalVerdict,
        )

    def runner_for(self, path: Path, segment_cap: int | None = None) -> Runner:
        """Wire one clinical task file into a ready-to-run generic runner.

        Args:
            path: Clinical stored task file.
            segment_cap: Optional number of initial segments to execute.

        Raises:
            ValueError: If the segment cap is less than one.
        """
        if segment_cap is not None and segment_cap < 1:
            msg = f"segment_cap must be at least 1, got {segment_cap}"
            raise ValueError(msg)
        import random

        from agentinstruct.agents import Agent
        from agentinstruct.runner import Runner
        from agentinstruct.session_store import SessionStore
        from agentinstruct.task import Task
        from clinical.tools import CLINICAL_TOOLSET, build_image_analysis_tool, reset_clinic_diary, upload_attachment

        stored = _stored(path)
        prompts = stored["prompts"]
        raw_segments = stored["segments"]
        if segment_cap is not None:
            raw_segments = raw_segments[:segment_cap]
        booking_references = [raw[BOOKING_REFERENCE] for raw in raw_segments if BOOKING_REFERENCE in raw]
        seed_id = stored["seed_id"]
        patient_id, _, session_id = seed_id.partition("/")
        days_ago = session_days_ago(stored)
        scratchpad = SessionStore.for_session(seed_id, self.output_dir, days_ago=days_ago)
        # A per-task, not per-run, random source: the same seed_id always picks the same
        # image-tool name variant, but different tasks vary -- see build_image_analysis_tool.
        toolset = [*CLINICAL_TOOLSET, build_image_analysis_tool(random.Random(seed_id))]
        return Runner(
            task=Task(
                seed_id=seed_id,
                segments=[segment_from(raw) for raw in raw_segments],
                user=Agent(
                    name=USER,
                    system=prompts[USER],
                    llm=self.talker,
                    judge=self.judge_for(USER_JUDGE, prompts),
                    max_attempts=self.max_attempts,
                ),
                assistant=Agent(
                    name=ASSISTANT,
                    system=prompts[ASSISTANT],
                    llm=self.talker,
                    tools=toolset,
                    deps=scratchpad,
                    judge=self.judge_for(AGENT_JUDGE, prompts),
                    max_attempts=self.max_attempts,
                ),
                judge=self.judge_for(TRACE_JUDGE, prompts),
                days_ago=days_ago,
                max_linked_visit=stored.get(SESSION_MAX_LINKED_VISIT, 0),
                upload=lambda media: upload_attachment(patient_id, session_id, media.name),
            ),
            output_dir=self.output_dir,
            store=scratchpad,
            restore_world=lambda: reset_clinic_diary(booking_references),
        )

    def run_all(
        self,
        task_dirs: Iterable[Path],
        segment_cap: int | None = None,
    ) -> Iterator[dict]:
        """Run every selected clinical task, continuing after a bad file.

        Args:
            task_dirs: Directories containing clinical task files.
            segment_cap: Optional number of initial segments per task.
        """
        for path in task_paths(task_dirs):
            try:
                yield self.runner_for(path, segment_cap).run()
            except Exception:
                logger.exception("Could not run clinical task %s", path)


def _provider(name: str):
    from agentinstruct.llm import DOUBLEWORD, OPENAI, OPENROUTER, TOGETHER

    providers = {
        DOUBLEWORD.name: DOUBLEWORD,
        OPENAI.name: OPENAI,
        OPENROUTER.name: OPENROUTER,
        TOGETHER.name: TOGETHER,
    }
    return providers[name]


def _talker(arguments: argparse.Namespace) -> LLM:
    from agentinstruct.llm import LLM

    return LLM(
        model=arguments.talker_model,
        provider=_provider(arguments.talker_provider),
        temperature=arguments.talker_temperature,
        max_tokens=arguments.talker_max_tokens,
    )


def _scorer(arguments: argparse.Namespace) -> LLM:
    from agentinstruct.llm import LLM

    return LLM(
        model=arguments.scorer_model,
        provider=_provider(arguments.scorer_provider),
        temperature=arguments.scorer_temperature,
        max_tokens=arguments.scorer_max_tokens,
    )


def parse_arguments() -> argparse.Namespace:
    """Parse clinical task-selection and model-policy options."""
    parser = argparse.ArgumentParser(description="Run stored clinical simulation tasks.")
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--task", action="append", type=Path, metavar="FILE")
    selected.add_argument("--task-dir", action="append", type=Path, metavar="DIRECTORY")
    parser.add_argument("--talker-provider", choices=("doubleword", "openai", "openrouter", "together"), default="doubleword")
    parser.add_argument("--talker-model", required=True)
    parser.add_argument("--talker-temperature", type=float)
    parser.add_argument("--talker-max-tokens", type=int)
    parser.add_argument("--scorer-provider", choices=("doubleword", "openai", "openrouter", "together"), default="doubleword")
    parser.add_argument("--scorer-model", required=True)
    parser.add_argument("--scorer-temperature", type=float)
    parser.add_argument("--scorer-max-tokens", type=int)
    parser.add_argument("--max-attempts", type=int, default=SCORED_ATTEMPTS,
                        help="drafts per turn; above 1 the judge coaches revisions, so the score no longer "
                             "measures the model alone")
    parser.add_argument("--segment-cap", type=int)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """Run selected clinical tasks from the command line."""
    from dotenv import load_dotenv

    arguments = parse_arguments()
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    sessions = Sessions(
        talker=_talker(arguments),
        scorer=_scorer(arguments),
        output_dir=arguments.output_dir,
        max_attempts=arguments.max_attempts,
    )
    if arguments.task:
        for path in _ordered_paths(arguments.task):
            trace = sessions.runner_for(path, arguments.segment_cap).run()
            logger.info("%s %s", trace["seed_id"], trace["status"])
        return
    for trace in sessions.run_all(arguments.task_dir, arguments.segment_cap):
        logger.info("%s %s", trace["seed_id"], trace["status"])


if __name__ == "__main__":
    main()
