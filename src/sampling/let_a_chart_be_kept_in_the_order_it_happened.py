"""Let a chart be kept in the order it happened.

A patient's visits are stored oldest first and numbered from one, and every record keeps them so but
one: PT000279 stores event 2 (twenty-one days ago) before event 1 (thirty-five days ago). The
timeline, the problem list and the chat segments that cite a visit all read it as 1 then 2, and
nothing addresses a visit by its place in the list (a visit is addressed by its own event index),
so the list is what is out of order.

A stable sort on the event index puts the two where the rest of the corpus keeps them. The visits
and their lab panels move together, because a record's panels are joined to its visits by position
when read and split back out the same way when written.

A booking names the facility where the patient was last seen, which is the last visit in the list, so
the three of PT000279's bookings that named event 1's facility were rebuilt by
`let_each_booking_belong_to_its_own_conversation` to name event 2's, the visit that is last in time.

Usage:
    python src/sampling/let_a_chart_be_kept_in_the_order_it_happened.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


def event_index_of(event: Dict[str, Any]) -> int:
    """A visit's own index."""
    return event["metadata"]["event_index"]


def is_out_of_order(events: List[Dict[str, Any]]) -> bool:
    """Whether a record lists a visit with a higher index before one with a lower.

    Args:
        events: One record's visits.

    Returns:
        `True` if the indices are not ascending.
    """
    indices = [event_index_of(event) for event in events]
    return indices != sorted(indices)


def _cohort(cohort: str, dry_run: bool) -> List[str]:
    """Put one cohort's out-of-order charts in order, returning the records that moved."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    moved = [mrn for mrn, events in charts.items() if is_out_of_order(events)]
    for mrn in moved:
        charts[mrn].sort(key=event_index_of)
    if moved and not dry_run:
        write(path, charts)
    return moved


def main() -> None:
    """Keep every chart in the order its visits happened."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES}))


if __name__ == "__main__":
    main()
