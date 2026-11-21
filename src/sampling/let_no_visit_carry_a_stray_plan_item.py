"""Let no visit carry a stray plan item.

`support_chronic_listings.add_review` builds a visit and moves the planned-timeline entry the builder
returns beside it into the patient's timeline; a key named `_plan_item` is how the builder hands that
entry over, and it is popped on the way. 150 visits across the two charts (37 train, 113 eval) still carry
it: a copy of the timeline entry, left inside the visit, that has since drifted from the entry it was
copied from (PT000045's eighteenth visit holds an entry numbered 17). Nothing reads it -- no module
looks a visit up by it, and the one that writes it pops it first -- and the stored-chart schema has no such
key. It is removed.

Usage:
    python src/sampling/let_no_visit_carry_a_stray_plan_item.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import correct_each_record, tallied

THE_STRAY_KEY = "_plan_item"


def the_stray_key_removed(visit: Dict[str, Any]) -> int:
    """Remove a visit's copy of its timeline entry, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        1 if the visit carried the key, 0 if not.
    """
    if THE_STRAY_KEY not in visit:
        return 0
    del visit[THE_STRAY_KEY]
    return 1


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Remove the stray key from every visit of one record.

    Args:
        patient: The patient (unused: the key is a copy, so nothing follows it).
        visits: The patient's visits, corrected in place.

    Returns:
        How many visits carried it.
    """
    return tallied({"visits carrying a stray plan item": sum(the_stray_key_removed(visit) for visit in visits)})


def main() -> None:
    """Let no visit carry a stray plan item."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
