"""Let a segment cite its visits oldest first.

A brief quotes the first visit a segment cites as the context ("Context: ...") and the rest under "The record also
holds later visits for this, in order", so the order of `linked_emr_event_indices` is the order of the story.
30 train and 1 eval segments cite two to four visits out of date order: PT000013 S-013 cites [17, 15], a
routine quarterly follow-up of 420 days ago and then "later visits" that is the admission of 510 days ago, and
PT000045 S-004 cites [6, 12, 11, 13] where 12 is dated 720 days back, 11 721 and 13 690. 15 of the 30 train
briefs say "later visits" of a visit that is earlier than the one quoted first. The other 418 train and 25 eval
multi-visit segments already cite oldest first.

The pass sorts each such segment's links by the date of the visit, oldest first, keeping the cited order
among visits of one day, except that the first link stays a visit about the segment's own topic where any is
(`test_a_citation_names_its_topic_in_its_first_link` pins that residue: two comorbidity visits older than the
topic's own would otherwise lead); the event index is the visit's own and is not its place in the chart, so the date is
read from the chart. The brief's quoted visits and its "later visits" wording follow from
`let_a_brief_quote_the_visit_it_cites`, the recap's from `let_the_recap_quote_the_visit_it_cites`, and the
held-out cohort's difficulty from `let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_segment_cite_its_visits_oldest_first.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from data.corpus_files import read, write
from sampling.integrity_corrections import parse_date_offset_days_ago
from sampling.integrity_rules import encounter_matches

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "emr.json"), "eval": ("session_seeds_eval.json", "emr_eval.json")}


def days_ago_by_index(visits: List[Dict[str, Any]]) -> Dict[int, float]:
    """How many days ago each of a patient's visits was, by its own event index.

    Args:
        visits: The patient's visits.

    Returns:
        The days ago, for each visit with a dated offset.
    """
    held: Dict[int, float] = {}
    for visit in visits:
        metadata = visit.get("metadata") or {}
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        if metadata.get("event_index") is not None and days is not None:
            held[int(metadata["event_index"])] = days
    return held


def oldest_first(links: List[int], days: Dict[int, float],
                 about_its_topic: Optional[Dict[int, bool]] = None) -> Optional[List[int]]:
    """A segment's links in date order, oldest first, with the first about the segment's own topic.

    Args:
        links: The visits a segment cites, in the order it cites them.
        days: How many days ago each visit was.
        about_its_topic: Which visits are about the segment's topic; where given, and some link is, the
            oldest of those leads.

    Returns:
        The links sorted by date (a stable sort, so a visit of the same day keeps its place), or `None`
        where a link names a visit the chart does not date.
    """
    if any(index not in days for index in links):
        return None
    ordered = sorted(links, key=lambda index: -days[index])
    on_topic = [index for index in ordered if (about_its_topic or {}).get(index)]
    if on_topic and not (about_its_topic or {}).get(ordered[0]):
        ordered.remove(on_topic[0])
        ordered.insert(0, on_topic[0])
    return ordered


def record_settled(record: Dict[str, Any], visits: List[Dict[str, Any]]) -> int:
    """Put one patient's multi-visit citations in date order, in place.

    Args:
        record: The patient's conversations, corrected in place.
        visits: The patient's visits.

    Returns:
        How many segments changed.
    """
    days = days_ago_by_index(visits)
    held = {int(visit["metadata"]["event_index"]): visit for visit in visits
            if (visit.get("metadata") or {}).get("event_index") is not None}
    changed = 0
    for sitting in record.get("sessions") or []:
        for segment in sitting.get("segments") or []:
            links = segment["linked_emr_event_indices"]
            topic = {index: encounter_matches(held[index], str(segment["specific_condition_name"]))
                     for index in links if index in held}
            wanted = oldest_first(links, days, topic) if len(links) > 1 else None
            if wanted is not None and wanted != links:
                segment["linked_emr_event_indices"] = wanted
                changed += 1
    return changed


def settle_cohort(cohort: str, dry_run: bool) -> int:
    """Put one cohort's citations in date order.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many segments changed.
    """
    seeds_file, charts_file = COHORT_FILES[cohort]
    seeds, charts = read(DATA_DIR / seeds_file), read(DATA_DIR / charts_file)
    changed = sum(record_settled(record, charts.get(mrn) or []) for mrn, record in seeds.items())
    if changed and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return changed


def main() -> None:
    """Let every segment cite its visits oldest first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}))


if __name__ == "__main__":
    main()
