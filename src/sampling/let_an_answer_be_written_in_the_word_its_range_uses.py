"""Write every dipstick answer in the word its own reference range uses.

A urine dipstick answers negative six thousand times in this corpus, and sixty of those answers
are written "-" instead. On the stick that is the same answer: a dash in the negative box is what
the reader is looking at. On the page it is not, because the range beside it reads "Negative" and
nothing can compare a dash with a word -- `outside_range` returns nothing at all, so sixty results
sit in the chart unreadable by every audit that reads the rest of them.

Each is a dipstick line -- glucose, ketones, blood, nitrites, leucocyte esterase -- judged against
"Negative" or "negative", and each is written in the word its own range uses, which is also the
word five thousand eight hundred and eighty-six of its own kind are written in. The flag does not
move: all sixty already read as normal, and a negative dipstick is.

Two other answers that look like placeholders are left alone. A blood culture reading "Pending"
is a culture that takes forty-eight hours, reported in a note written on the first day. And
"Sensitivity: N/A" against "Not applicable" is the right answer where nothing grew: there is no
organism to test.

Usage:
    python src/sampling/let_an_answer_be_written_in_the_word_its_range_uses.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# A dash in the negative box, in every form a stick is read off: a hyphen, two, or an en dash.
A_DASH_FOR_AN_ANSWER = re.compile(r"^\s*(?:-{1,2}|–|—)\s*$")
# The range a dipstick's negative box is judged against, and so the word the answer belongs in.
A_RANGE_THAT_MEANS_NOTHING_WAS_FOUND = re.compile(r"^\s*negative\s*$", re.I)


def the_answer_its_range_uses(metric: Dict[str, Any]) -> Optional[str]:
    """The word a dash of an answer belongs in, or `None` where it is not one.

    Args:
        metric: One reading, as recorded.

    Returns:
        The range's own word for the answer, e.g. `'Negative'`.
    """
    if not A_DASH_FOR_AN_ANSWER.match(str(metric.get("observed_value") or "")):
        return None
    reference = str(metric.get("reference_range") or "")
    if not A_RANGE_THAT_MEANS_NOTHING_WAS_FOUND.match(reference):
        return None
    return reference.strip()


def answered(metric: Dict[str, Any]) -> Optional[str]:
    """Write one dash of an answer in its range's own word, in place.

    Args:
        metric: One reading, as recorded. Modified in place.

    Returns:
        A short word for what was put right, or `None` when nothing needed it.
    """
    answer = the_answer_its_range_uses(metric)
    if answer is None:
        return None
    metric["observed_value"] = answer
    return "a dipstick answer written in its range's own word"


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Write one cohort's dash answers, counting what each put right."""
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for events in chart.values():
        for event in events:
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    what = answered(metric)
                    if what:
                        counts[what] = counts.get(what, 0) + 1
    if not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Write every dipstick answer in the word its own reference range uses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
