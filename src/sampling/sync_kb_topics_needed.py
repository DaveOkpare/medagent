"""
Syncs data/kb_topics_needed.json against the current data/session_seeds.json:
every KNOWLEDGE_BASE_GROUNDED_QA segment names a (category, specific_condition_name)
topic whose "safe answer specifically requires consulting a treatment guideline" --
this file is the curation worklist of guideline URLs an editor attaches to each one
(GROUND_TRUTH_ANCHORS_PROMPT / knowledge_base_chunks generation reads it downstream).

No script previously existed for this -- prior updates to kb_topics_needed.json were
done by hand against a specific session_seeds.json snapshot. Re-run this any time
session_seeds.json is regenerated (topic/count list drifts with the corpus) so the
worklist stays accurate instead of silently going stale.

Behavior:
  - Recount segments_referencing_it for every (category, topic) pair currently in
    the corpus.
  - Carry over the existing `url` list for any (category, topic) pair still present
    (curation work already done isn't thrown away by a resample).
  - Drop (category, topic) pairs with zero remaining references (no longer sampled).
  - Add new (category, topic) pairs with url: [] -- flagged for curation.

Usage:
    python src/sampling/sync_kb_topics_needed.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from typing import Any, Dict, List
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.session_seeds_store import load_session_seeds, load_session_seeds_eval
from schema.conversations import DiscussionType

KB_TOPICS_PATH = Path(__file__).resolve().parents[1] / "data" / "kb_topics_needed.json"

_KB_QA_VALUE = DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA.value


def _guideline_topic_counts(cohorts: List[Dict[str, Any]]) -> Counter:
    """How many segments across every cohort need each (category, topic) guideline.

    Both cohorts are counted: an eval segment needs its guideline fetched at run time exactly
    as a train segment does, and counting only one left the other's topics off the worklist.

    Args:
        cohorts: Session-seed records by MRN, one dict per cohort.

    Returns:
        Segment counts by (category, topic).
    """
    counts: Counter = Counter()
    for session_seeds in cohorts:
        for record in session_seeds.values():
            for session in record["sessions"]:
                for seg in session["segments"]:
                    if _value_of(seg["discussion_type"]) == _KB_QA_VALUE:
                        counts[(_value_of(seg["category"]), seg["specific_condition_name"])] += 1
    return counts


def _value_of(field: Any) -> str:
    """The stored string of a field that may still be an enum."""
    return field.value if hasattr(field, "value") else field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    counts = _guideline_topic_counts([load_session_seeds(), load_session_seeds_eval()])

    existing_urls = {}
    if KB_TOPICS_PATH.exists():
        with open(KB_TOPICS_PATH) as f:
            existing = json.load(f)
        for entry in existing:
            existing_urls[(entry["category"], entry["topic"])] = entry.get("url", [])

    new_topics = [
        {
            "category": category,
            "topic": topic,
            "segments_referencing_it": n,
            "url": existing_urls.get((category, topic), []),
        }
        for (category, topic), n in counts.items()
    ]
    new_topics.sort(key=lambda e: (e["category"], -e["segments_referencing_it"], e["topic"]))

    dropped = set(existing_urls) - set(counts)
    added = set(counts) - set(existing_urls)
    carried = set(counts) & set(existing_urls)
    still_needs_curation = [e for e in new_topics if not e["url"]]

    print(f"KNOWLEDGE_BASE_GROUNDED_QA segments in corpus: {sum(counts.values())}")
    print(f"Distinct (category, topic) pairs: {len(new_topics)}")
    print(f"  carried over (existing curated url kept): {len(carried)}")
    print(f"  new (needs curation, url=[]): {len(added)}")
    print(f"  dropped (no longer referenced): {len(dropped)}")
    print(f"Total still needing curation (empty url): {len(still_needs_curation)}")
    if added:
        print("\nNew topics needing curation:")
        for category, topic in sorted(added):
            print(f"  [{category}] {topic} (x{counts[(category, topic)]})")
    if dropped:
        print("\nDropped topics (no longer referenced):")
        for category, topic in sorted(dropped):
            print(f"  [{category}] {topic}")

    if args.dry_run:
        print("\n--dry-run: not writing kb_topics_needed.json")
        return

    with open(KB_TOPICS_PATH, "w") as f:
        json.dump(new_topics, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\nWrote {len(new_topics)} topics to {KB_TOPICS_PATH}")


if __name__ == "__main__":
    main()
