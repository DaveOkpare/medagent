"""
CLI entrypoint for the segment_details stage. Run this once the session seeds are final --
the briefs describe what each segment's metadata already says, so anything that changes a
segment should run before this, not after.

    python src/jobs/segment_details/run.py submit
    python src/jobs/segment_details/run.py collect <run_dir> [--wait]
    python src/jobs/segment_details/run.py retry <run_dir>

A run of 16,928 requests does not come back whole. `collect` writes `unresolved.json` into
the run directory naming every request that failed at the API, came back empty, or came back
and failed validation; `retry` resends exactly those as a new batch, which is itself
collectable and retryable. Repeat until `collect` reports nothing unresolved.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # -> src/

from jobs.common.config import BatchJobConfig
from jobs.common.pipeline import collect_stage, retry_stage, submit_stage
from jobs.segment_details.build_batch_input import STAGE_DIR, build_requests
from jobs.segment_details.parse_batch_output import parse_and_merge

STAGE_NAME = "segment_details"


def submit(config: BatchJobConfig = None):
    return submit_stage(STAGE_NAME, STAGE_DIR, build_requests, config)


def collect(run_dir: str, config: BatchJobConfig = None, wait: bool = False):
    collect_stage(Path(run_dir), parse_and_merge, config, wait=wait)


def retry(run_dir: str, config: BatchJobConfig = None):
    return retry_stage(STAGE_NAME, STAGE_DIR, Path(run_dir), config)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("submit", "collect", "retry"):
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "submit":
        submit()
    elif sys.argv[1] == "collect":
        collect(sys.argv[2], wait="--wait" in sys.argv)
    else:
        retry(sys.argv[2])
