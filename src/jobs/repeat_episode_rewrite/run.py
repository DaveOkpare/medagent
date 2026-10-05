"""Rewrite the visits that record an illness the patient has already had as though it were new.

    python src/jobs/repeat_episode_rewrite/run.py build
    python src/jobs/repeat_episode_rewrite/run.py submit
    python src/jobs/repeat_episode_rewrite/run.py status
    python src/jobs/repeat_episode_rewrite/run.py collect

`build` writes one request per visit listed in `data/repeat_episodes.json`, `submit` starts the job,
`status` reports it, and `collect` downloads the answers, checks that each one now looks back at the
earlier episode, and puts the ones that hold up in place of the notes that denied it.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterator

from jobs.common.doubleword_batch_client import download, status, submit, write_input
from jobs.repeat_episode_rewrite.build_batch_input import COHORTS, requests_for
from jobs.repeat_episode_rewrite.parse_batch_output import merge

RUN_DIR = Path(__file__).resolve().parent / "runs"
INPUT_NAME = "batch_input.jsonl"
OUTPUT_NAME = "batch_output.jsonl"
STATE_NAME = "batch_state.json"

MODEL = "openai/gpt-oss-120b"
# One note in four sections, and a reasoning model shares this budget with its own thinking.
REQUEST_BODY = {"model": MODEL, "temperature": 0.7, "top_p": 0.95, "max_tokens": 8000}


def _requests(cohort: str, limit: int) -> Iterator[Dict]:
    """The rewrite requests for one run."""
    made = 0
    for name in (COHORTS if cohort == "both" else (cohort,)):
        for request in requests_for(name):
            if limit and made >= limit:
                return
            made += 1
            yield request


def build(arguments: argparse.Namespace) -> Dict:
    """Write the batch input for every listed visit."""
    written = write_input(_requests(arguments.cohort, arguments.limit), RUN_DIR / INPUT_NAME, REQUEST_BODY)
    return {"requests": written, "input": str(RUN_DIR / INPUT_NAME)}


def start(arguments: argparse.Namespace) -> Dict:
    """Upload the input and start the batch."""
    job_id = submit(RUN_DIR / INPUT_NAME)
    (RUN_DIR / STATE_NAME).write_text(json.dumps({"job_id": job_id}), encoding="utf-8")
    return {"job_id": job_id}


def report(arguments: argparse.Namespace) -> Dict:
    """Where the batch has got to."""
    return status(json.loads((RUN_DIR / STATE_NAME).read_text(encoding="utf-8"))["job_id"])


def collect(arguments: argparse.Namespace) -> Dict:
    """Download the answers, check them, and put the ones that hold up in place."""
    job_id = json.loads((RUN_DIR / STATE_NAME).read_text(encoding="utf-8"))["job_id"]
    lines = download(job_id, RUN_DIR / OUTPUT_NAME)
    written, refused = merge(RUN_DIR / OUTPUT_NAME)
    return {"answers": lines, "rewritten": written, "refused": refused}


STAGES = {"build": build, "submit": start, "status": report, "collect": collect}


def main() -> None:
    """Run one stage, named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(STAGES))
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many requests (0 means all)")
    arguments = parser.parse_args()
    print(json.dumps(STAGES[arguments.stage](arguments), indent=1, default=str))


if __name__ == "__main__":
    main()
