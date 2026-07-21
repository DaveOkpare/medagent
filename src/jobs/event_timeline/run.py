"""
CLI entrypoint for the event_timeline stage. Run this after eventplan's
`collect` has populated data/patients.json's expected_event_timeline fields.

    python src/jobs/event_timeline/run.py submit
    python src/jobs/event_timeline/run.py collect <run_dir> [--wait]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/jobs/event_timeline/run.py -> parents[2] == src/

from jobs.common.config import BatchJobConfig
from jobs.common.pipeline import collect_stage, submit_stage
from jobs.event_timeline.build_batch_input import STAGE_DIR, build_requests
from jobs.event_timeline.parse_batch_output import parse_and_merge

STAGE_NAME = "event_timeline"


def submit(config: BatchJobConfig = None):
    return submit_stage(STAGE_NAME, STAGE_DIR, build_requests, config)


def collect(run_dir: str, config: BatchJobConfig = None, wait: bool = False):
    collect_stage(Path(run_dir), parse_and_merge, config, wait=wait)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("submit", "collect"):
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] == "submit":
        submit()
    else:
        if len(sys.argv) < 3:
            print("Usage: python src/jobs/event_timeline/run.py collect <run_dir> [--wait]")
            sys.exit(1)
        collect(sys.argv[2], wait="--wait" in sys.argv[3:])
