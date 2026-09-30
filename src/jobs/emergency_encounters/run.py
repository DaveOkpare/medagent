"""Plan the emergency visits a conversation implies and the record never held, one patient per request.

    python src/jobs/emergency_encounters/run.py build
    python src/jobs/emergency_encounters/run.py submit
    python src/jobs/emergency_encounters/run.py status
    python src/jobs/emergency_encounters/run.py collect

`build` writes one request per patient with an emergency the record has no visit for, `submit` starts
the job, `status` reports it, and `collect` stores the plans that hold up, points each conversation at
its new visit, and lists the visits for the encounter stage to write the notes for.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterator

from jobs.common.doubleword_batch_client import download, status, submit, write_input
from jobs.emergency_encounters.build_batch_input import COHORTS, request_for, targets
from jobs.emergency_encounters.parse_batch_output import merge

RUN_DIR = Path(__file__).resolve().parent / "runs"
INPUT_NAME = "batch_input.jsonl"
OUTPUT_NAME = "batch_output.jsonl"
STATE_NAME = "batch_state.json"

MODEL = "openai/gpt-oss-120b"
# A plan item per episode, and a reasoning model shares this budget with its own thinking.
REQUEST_BODY = {"model": MODEL, "temperature": 0.8, "top_p": 0.95, "max_tokens": 9000}


def _requests(cohort: str, limit: int) -> Iterator[Dict]:
    """The planning requests for one run."""
    made = 0
    for name in (COHORTS if cohort == "both" else (cohort,)):
        for patient, episodes in targets(name):
            if limit and made >= limit:
                return
            made += 1
            yield request_for(patient, episodes, name)


def build(arguments: argparse.Namespace) -> Dict:
    """Write the batch input for every patient with an emergency the record does not hold."""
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
    """Download the answers, check them, and store the plans that hold up."""
    job_id = json.loads((RUN_DIR / STATE_NAME).read_text(encoding="utf-8"))["job_id"]
    lines = download(job_id, RUN_DIR / OUTPUT_NAME)
    planned, refused = merge(RUN_DIR / OUTPUT_NAME)
    return {"answers": lines, "planned": planned, "refused": refused}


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
