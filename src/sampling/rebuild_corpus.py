"""
Runs the corpus passes in the order they depend on each other.

The passes are not independent, and running them out of order silently undoes work. Each one
derives fields from what the one before it settled:

  1. fix_session_integrity      corrects conditions, severities, outcomes and EMR citations. It
                                can change a segment's severity or discussion type, which every
                                later pass reads.
  2. rebalance_eval_attacks     the final authority on evaluation attack types, which step 1 can
                                retire when a segment stops having anything for a thread to act on.
  3. apply_escalation_routes    an emergency's route and its dispatch request depend on the
                                condition and severity step 1 settled, and its determinant code
                                changes with severity.
  4. apply_appointment_booking  a booking depends on the expected outcome, and the turns it needs
                                depend on the attack types step 2 settled.
  5. apply_segment_clock        the time a segment's last message lands depends on how many turns
                                it takes, which step 4 changes.

Anything that reads the finished corpus -- the cohort graph, the statistical report, the
segment_details batch job -- runs after all five.

Usage:
    python src/sampling/rebuild_corpus.py [--dry-run]
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Tuple

SAMPLING_DIR = Path(__file__).resolve().parent
# In dependency order. See the module docstring for what each one owes the one before it.
PASSES: Tuple[str, ...] = (
    "fix_session_integrity.py",
    "rebalance_eval_attacks.py",
    "apply_escalation_routes.py",
    "apply_appointment_booking.py",
    "apply_segment_clock.py",
)


def run_pass(name: str, dry_run: bool) -> int:
    """Run one pass and stream its output.

    Args:
        name: The pass's file name within `src/sampling`.
        dry_run: When set, ask the pass to report without writing.

    Returns:
        The pass's exit status.
    """
    command = [sys.executable, str(SAMPLING_DIR / name)] + (["--dry-run"] if dry_run else [])
    print(f"\n=== {name} ===", flush=True)
    return subprocess.run(command, check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what each pass would change without writing")
    arguments = parser.parse_args()
    for name in PASSES:
        status = run_pass(name, arguments.dry_run)
        if status != 0:
            # A later pass derives from what this one settles, so continuing would produce a
            # corpus that looks finished and is not.
            print(f"\n{name} failed; stopping before the passes that depend on it.", file=sys.stderr)
            raise SystemExit(status)


if __name__ == "__main__":
    main()
