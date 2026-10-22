"""Set each laboratory result's abnormal flag from the range printed beside it.

Every metric in the corpus carries three things: a value, the reference range it is judged against,
and `is_abnormal`. Six thousand seven hundred and thirty of them carry a flag the other two
contradict -- a mean cell haemoglobin of 34 pg against a range of 27-33 flagged normal, a
haemoglobin of 16.3 g/dL against 11.5-16.5 flagged abnormal, a red cell count of 6.7 x10^12/L
against 4.5-5.9 flagged normal. The flag is what a reader's eye goes to and what the viewer colours,
so a wrong one is a result misread before it is read.

There is nothing to decide here: the value and the range are both on the page, and `outside_range`
is the same reading a clinician makes of them. Where the two cannot be compared as numbers -- a
titre, a viral load on a different exponent, a qualitative answer -- the flag is left exactly as it
stands, because guessing at it would be worse than inheriting it.

Usage:
    python src/sampling/let_each_result_be_flagged_by_its_own_range.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}


def the_flags_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Set every comparable result's abnormal flag from its own value and range.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many flags changed.
    """
    changed = 0
    for events in emr.values():
        for event in events:
            for panel in event.get("lab_results") or ():
                for metric in panel.get("metrics") or ():
                    beyond = outside_range(metric.get("observed_value"),
                                           metric.get("reference_range"))
                    if beyond is None or metric.get("is_abnormal") == beyond:
                        continue
                    metric["is_abnormal"] = beyond
                    tally["a result flagged normal, outside its own range" if beyond
                          else "a result flagged abnormal, inside its own range"] += 1
                    changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_flags_settled(emr, tally) and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} flags corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
