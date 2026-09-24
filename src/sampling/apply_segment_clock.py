"""
Puts a day and a time on every chat segment.

The corpus knows how long ago each session happened but not what day of the week it was, which
is exactly what an appointment conversation turns on: whether the clinic is open tomorrow,
whether the patient is at work, how far away "next Monday" is. This pass places every session on
the frozen year in `data/calendar_snapshot.py` and stamps each segment with the moment its last
message lands -- weekday, date, month and clock time, and its position in the session.

No year is stored, so nothing here expires. The harness states which day it is treating as today
and the rest follows.

Run this after any pass that changes a segment's turn count, since the clock advances through a
session at the rate the conversation is actually spoken.

Usage:
    python src/sampling/apply_segment_clock.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.segment_clock import clock_record, segment_end_points

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEEDS_FILES: Tuple[Tuple[str, str], ...] = (("train", "session_seeds.json"), ("eval", "session_seeds_eval.json"))


def run_cohort(seeds_file: str, dry_run: bool) -> Counter:
    """Stamp every segment in one cohort with when it happens.

    Args:
        seeds_file: The cohort's session-seeds file name.
        dry_run: When set, report without writing.

    Returns:
        How many segments changed, and how many fall on a day the clinic is shut.
    """
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, record in seeds.items():
        for session in record["sessions"]:
            points = segment_end_points(mrn, session)
            for position, (segment, point) in enumerate(zip(session["segments"], points), start=1):
                stamped = clock_record(point, position)
                counts["changed"] += segment.get("when") != stamped
                segment["when"] = stamped
                counts[point.weekday] += 1
    if not dry_run:
        (DATA_DIR / seeds_file).write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, seeds_file in SEEDS_FILES:
        counts = run_cohort(seeds_file, arguments.dry_run)
        spread = "  ".join(f"{day[:3]}={counts[day]}" for day in
                           ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
        print(f"{name}: {counts['changed']} segments stamped with a day and time ({spread})")


if __name__ == "__main__":
    main()
