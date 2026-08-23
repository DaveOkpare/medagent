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
from agentinstruct.llm import TOGETHER
from agentinstruct.runner import Runner
from agentinstruct.task import Task
from agentinstruct.tools import toolset

CONFIG = RunConfig(model="openai/gpt-oss-120b", provider=TOGETHER, toolset=toolset)

TASK_FILE = Path("tasks/PT000001_S-001.json")
OUTPUT_DIR = Path("simulation_traces")

# Every turn costs four model calls (two drafts, two judgements) before any
# revision. None runs the task's own plan; set an integer to cap a trial run.
TURN_CAP: int | None = 20


def capped(task: Task, turns: int | None) -> Task:
    """The task, run no longer than `turns`.

    Args:
        task: The loaded task.
        turns: A turn ceiling, or `None` to run the task's own plan.
    """
    if turns is None:
        return task
    return dataclasses.replace(task, total_turns=min(turns, task.total_turns))


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # One INFO line per HTTP request would bury the per-turn progress.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    task = capped(Task.load(TASK_FILE), TURN_CAP)
    trace = Runner.from_task(task, CONFIG, OUTPUT_DIR).run()
    logging.info("cost: $%.4f | accepted: %s", trace["metrics"]["total_cost_usd"], trace["metrics"]["accepted"])


if __name__ == "__main__":
    main()
