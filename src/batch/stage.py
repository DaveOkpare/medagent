"""Finds the two functions the runner needs from a stage under jobs/.

Every stage exposes build_requests() in build_batch_input.py and parse_and_merge()
in parse_batch_output.py, so the stage name is all the runner has to be told.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

from batch import SRC_DIR

DEFAULT_STAGE = "event_timeline"
JOBS_DIR = SRC_DIR / "jobs"


@dataclass(frozen=True)
class Stage:
    name: str
    build_requests: Callable  # (BatchJobConfig) -> list of requests still to generate
    parse_and_merge: Callable  # (Path) -> (merged count, [(custom_id, error)])


def load_stage(name: str) -> Stage:
    return Stage(
        name=name,
        build_requests=import_module(f"jobs.{name}.build_batch_input").build_requests,
        parse_and_merge=import_module(f"jobs.{name}.parse_batch_output").parse_and_merge,
    )


def stage_names() -> list[str]:
    """The stage directories that follow the convention, offered as the CLI's --stage choices."""
    return sorted(path.name for path in JOBS_DIR.iterdir() if (path / "build_batch_input.py").exists())
