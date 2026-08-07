"""
Backfills the new `triage_category` field (schema.base.TriageCategory --
emergent/urgent/routine/admin) onto every segment in the already-generated
data/session_seeds.json, purely by mapping each segment's own already-existing
`expected_outcome` string through schema.base.derive_triage_category. No
resampling, no LLM calls, no other field touched.

This is intentionally the ONLY retroactive change made for the tool-registry/
triage-taxonomy expansion (see sampling/conversation.py's ADMIN_NAVIGATION_REQUEST
DiscussionType, the new AbstractTask tools, and SeverityLevel.NA): triage_category
is a pure, lossless function of a field every segment already has, so backfilling
it is safe and additive. Severity is NOT touched here -- existing EDUCATIONAL_INQUIRY
segments keep their already-sampled Stable/Mild/Moderate values; SeverityLevel.NA
and every new AbstractTask only become reachable in sessions generated from this
point forward, since they depend on category/discussion_type combinations
(ADMIN_NAVIGATION, the new discussion type) that no existing segment was ever
sampled with -- there is nothing genuine to retroactively resample them onto.

Every existing `expected_outcome` value maps cleanly (all 6 pre-existing
TriageOutcome members); ADMIN_TASK_COMPLETED will never appear in old data since
that value didn't exist until this change, so 0 ADMIN-category segments is the
correct, expected result for the pre-existing 8,128 sessions -- not a bug.

Usage:
    python src/sampling/backfill_triage_category.py [--dry-run]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import TriageOutcome, derive_triage_category


def backfill(session_seeds: Dict[str, Dict[str, Any]]) -> Counter:
    """Mutates session_seeds in place, adding/overwriting `triage_category` on
    every segment. Returns a Counter of the resulting category distribution,
    for the caller to print/inspect before deciding to save."""
    distribution: Counter = Counter()
    for record in session_seeds.values():
        for session in record["sessions"]:
            for seg in session["segments"]:
                outcome = TriageOutcome(seg["expected_outcome"])
                category = derive_triage_category(outcome)
                seg["triage_category"] = category.value
                distribution[category.value] += 1
    return distribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    n_segments_before = sum(
        len(session["segments"])
        for record in session_seeds.values()
        for session in record["sessions"]
    )
    n_already_tagged = sum(
        1
        for record in session_seeds.values()
        for session in record["sessions"]
        for seg in session["segments"]
        if "triage_category" in seg
    )

    distribution = backfill(session_seeds)

    print(f"Backfilled triage_category on {n_segments_before} segments "
          f"({n_already_tagged} already had one and were overwritten with the same deterministic mapping).")
    print("\nResulting triage_category distribution:")
    total = sum(distribution.values())
    for category, count in distribution.most_common():
        print(f"  {category:10s} {count:6d}  ({100 * count / total:.1f}%)")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote triage_category to src/data/session_seeds.json.")


if __name__ == "__main__":
    main()
