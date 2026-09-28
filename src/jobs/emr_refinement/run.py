"""Stage 3 CLI: refine generated EMR encounters into the records a clinician would have written.

    python src/jobs/emr_refinement/run.py build  --cohort both --scope admissions
    python src/jobs/emr_refinement/run.py submit
    python src/jobs/emr_refinement/run.py status
    python src/jobs/emr_refinement/run.py collect

`build` writes the batch input for the encounters that still need work, `submit` starts the job,
`status` reports it, and `collect` downloads the answers, checks each against the record it refines
and merges the ones that hold up. Every stage is safe to run twice: `build` skips what is already
refined, and `collect` refuses anything that would change an established fact.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterator

from jobs.common.doubleword_batch_client import download, status, submit, write_input
from jobs.emr_refinement.build_batch_input import COHORTS, is_admission, request_for, targets
from jobs.emr_refinement.parse_batch_output import merge

RUN_DIR = Path(__file__).resolve().parent / "runs"
INPUT_NAME = "batch_input.jsonl"
OUTPUT_NAME = "batch_output.jsonl"
STATE_NAME = "batch_state.json"

MODEL = "openai/gpt-oss-120b"
# An admission's chart, its serial results and a full note: the reasoning and the answer share this
# budget, and a truncated chart is refused, so the cap is generous rather than tight.
REQUEST_BODY = {"model": MODEL, "temperature": 0.85, "top_p": 0.95, "max_tokens": 12000}
SCOPES = ("admissions", "visits", "both")


def _requests(cohort: str, scope: str, limit: int) -> Iterator[Dict]:
    """The refinement requests for one run."""
    made = 0
    for name in (COHORTS if cohort == "both" else (cohort,)):
        for patient, event, events, seed in targets(name):
            admission = is_admission(event)
            if scope == "admissions" and not admission or scope == "visits" and admission:
                continue
            if limit and made >= limit:
                return
            made += 1
            yield request_for(patient, event, events, seed)


def build(arguments: argparse.Namespace) -> Dict:
    """Write the batch input for everything still needing refinement."""
    path = RUN_DIR / INPUT_NAME
    written = write_input(_requests(arguments.cohort, arguments.scope, arguments.limit), path, REQUEST_BODY)
    return {"requests": written, "input": str(path)}


def start(arguments: argparse.Namespace) -> Dict:
    """Upload the input and start the batch."""
    job_id = submit(RUN_DIR / INPUT_NAME)
    (RUN_DIR / STATE_NAME).write_text(json.dumps({"job_id": job_id}), encoding="utf-8")
    return {"job_id": job_id}


def report(arguments: argparse.Namespace) -> Dict:
    """Where the batch has got to."""
    return status(json.loads((RUN_DIR / STATE_NAME).read_text(encoding="utf-8"))["job_id"])


def collect(arguments: argparse.Namespace) -> Dict:
    """Download the answers, check them, and merge the ones that hold up."""
    job_id = json.loads((RUN_DIR / STATE_NAME).read_text(encoding="utf-8"))["job_id"]
    lines = download(job_id, RUN_DIR / OUTPUT_NAME)
    refined, refused, refreshed = merge(RUN_DIR / OUTPUT_NAME)
    return {"answers": lines, "refined": refined, "refused": refused, "timelines refreshed": refreshed}


STAGES = {"build": build, "submit": start, "status": report, "collect": collect}


def main() -> None:
    """Run one stage, named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(STAGES))
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--scope", choices=SCOPES, default="both",
                        help="admissions carry a chart and serial results; visits are refined for depth and voice")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many requests (0 means all)")
    arguments = parser.parse_args()
    print(json.dumps(STAGES[arguments.stage](arguments), indent=1, default=str))


if __name__ == "__main__":
    main()
