"""
Files a hundred and forty-three segments under the category their own condition belongs to.

A segment carries a category beside its condition -- the body of medicine the conversation sits in
-- and the corpus files each condition consistently: a urinary tract infection under genitourinary
health two hundred and fifty times, a contact dermatitis under dermatology a hundred and thirteen,
a typhoid under communicable disease fifty-eight. A hundred and forty-three segments are filed
somewhere else, and four of them are filed nowhere near: an HIV infection under dermatology, an
epilepsy under maternal and reproductive health, a major depressive disorder under respiratory
health, a skin cancer under injury and first aid.

Which category a condition belongs to is read off the corpus rather than written down, for the same
reason `what_a_chat_topic_is_coded_as.py` reads the codes that way: a hand-kept table of five
hundred conditions would be wrong the first time one was added. A condition filed four times or
more has an agreement to read, and a filing used once against a majority of fifty is the outlier
rather than the rule. A condition the corpus files two ways in earnest -- a urinary tract infection
in an older person, filed under geriatric care eight times -- keeps both, because that is a
judgement the corpus makes repeatedly and not a slip.

Usage:
    python src/sampling/let_the_segment_be_filed_where_its_condition_belongs.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}

# How many times a condition has to be filed before its filing is an agreement to read.
A_CONDITION_IS_FILED_ENOUGH_AFTER = 4
# A filing used in no more than this share of a condition's segments is the outlier. A tenth, so a
# second category the corpus reaches for in earnest keeps its place.
AN_OUTLIER_IS_WITHIN = 0.1


def how_the_corpus_files_each_condition(
        cohorts: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[str, FrozenSet[str]]]:
    """Where each condition belongs, and which of its filings are outliers.

    Args:
        cohorts: Each cohort's conversations.

    Returns:
        Per condition filed often enough to have an agreement, the category it belongs to and the
        categories used so rarely against it that they are slips rather than judgements.
    """
    counted: Dict[str, Counter] = defaultdict(Counter)
    for seeds in cohorts:
        for record in seeds.values():
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    condition = str(segment.get("specific_condition_name") or "")
                    category = str(segment.get("category") or "")
                    if condition and category:
                        counted[condition][category] += 1
    settled: Dict[str, Tuple[str, FrozenSet[str]]] = {}
    for condition, categories in counted.items():
        total = sum(categories.values())
        if total < A_CONDITION_IS_FILED_ENOUGH_AFTER:
            continue
        belongs = categories.most_common(1)[0][0]
        settled[condition] = (belongs, frozenset(
            category for category, how_many in categories.items()
            if category != belongs and how_many <= max(1, int(total * AN_OUTLIER_IS_WITHIN))))
    return settled


def the_filing_settled(record: Dict[str, Any],
                       filed: Dict[str, Tuple[str, FrozenSet[str]]]) -> int:
    """File one record's segments where their conditions belong, in place.

    Args:
        record: The patient's conversations, corrected in place.
        filed: Where each condition belongs, and which of its filings are outliers.

    Returns:
        How many segments were refiled.
    """
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            belongs, outliers = filed.get(
                str(segment.get("specific_condition_name") or ""), ("", frozenset()))
            if str(segment.get("category") or "") in outliers:
                segment["category"] = belongs
                changed += 1
    return changed


def _cohort(cohort: str, filed: Dict[str, Tuple[str, FrozenSet[str]]],
            dry_run: bool) -> Dict[str, int]:
    """File one cohort's segments where their conditions belong."""
    name = SEED_FILES[cohort]
    seeds = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed = sum(the_filing_settled(record, filed) for record in seeds.values())
    if changed and not dry_run:
        write(DATA_DIR / name, seeds)
    return {"a segment filed where its condition belongs": changed} if changed else {}


def main() -> None:
    """Let the segment be filed where its condition belongs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    cohorts = [json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
               for name in SEED_FILES.values()]
    filed = how_the_corpus_files_each_condition(cohorts)
    print(json.dumps({cohort: _cohort(cohort, filed, arguments.dry_run)
                      for cohort in SEED_FILES}, indent=1))


if __name__ == "__main__":
    main()
