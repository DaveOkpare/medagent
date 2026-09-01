"""Wiring. Everything that varies per run -- which models, which task, how many
turns -- is set here and nowhere else.

    PYTHONPATH=src uv run python -m agentinstruct.build_tasks   # once, offline
    PYTHONPATH=src uv run python -m agentinstruct.main          # per run
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

from dotenv import load_dotenv

from agentinstruct.env import RunConfig
from agentinstruct.llm import DOUBLEWORD
from agentinstruct.runner import Runner
from agentinstruct.task import Task

CONFIG = RunConfig(model="meta-models/Muse-Glimmer-30B", provider=DOUBLEWORD)

TASK_FILE = Path("tasks/PT000360_S-012.json")
OUTPUT_DIR = Path("simulation_traces")

# Every turn costs four model calls (two drafts, two judgements) before any
# revision, and a segment is up to 70 turns. None runs the task's own plan; set
# an integer to stop a trial run after that many segments.
SEGMENT_CAP: int | None = 2


def capped(task: Task, segments: int | None) -> Task:
    """The task, run no further than its first `segments` segments.

    Truncating the list rather than a turn total means a trial run stops on a
    boundary and the trace says which segments were actually run, instead of
    carrying four segments that were never reached.

    Args:
        task: The loaded task.
        segments: How many segments to run, or `None` to run the task's own plan.
    """
    if segments is None:
        return task
    return dataclasses.replace(task, segments=task.segments[:segments])


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # One INFO line per HTTP request would bury the per-turn progress.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    task = capped(Task.load(TASK_FILE), SEGMENT_CAP)
    trace = Runner.from_task(task, CONFIG, OUTPUT_DIR).run()
    logging.info("cost: $%.4f | accepted: %s", trace["metrics"]["total_cost_usd"], trace["metrics"]["accepted"])


if __name__ == "__main__":
    main()
