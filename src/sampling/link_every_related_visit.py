"""
Gives a conversation every visit its question touches, and a brief that names them all.

A conversation looking back on a long-term problem cited one visit, and the record often holds several
for the same problem -- including the ones written into this corpus's gaps. Citing only the oldest
leaves the assistant reading a single review from two years ago when the record has the flare that came
after it, which is the context the answer needs.

Two things were wrong, and they have to be fixed together. The links named one visit where they should
name every visit for that problem up to the day of the conversation. And the brief that tells the
user-simulator how to play the exchange quotes whichever visit was listed first and no other, so a
segment given three visits still described one -- 152 segments across the corpus link two or more
visits and not one of them named them all.

The links are extended, and each brief gains a sentence naming the later visits in the order they
happened, placed immediately after the visit it already quotes so that every addendum a later pass
appended survives untouched.

Usage:
    python src/sampling/link_every_related_visit.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks

from data.clinical_text import folded

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}

# Where a brief already quotes the visit it was built from: `Back then: "..."`.
QUOTED_VISIT = re.compile(r'"[^"]{40,}?"')
# What a brief says when it was built for a conversation that cited no visit. Once the conversation
# cites one, the sentence is untrue and the visit's own words go in its place.
NO_RECORD = re.compile(r"that visit isn't tied to one single logged record here, so ground it in the "
                       r"patient's own recollection instead\.")
# How the later visits are named, after the one the brief already quotes. The brief this follows ends
# its own quotation inside the quotes, so this one does too rather than adding a stop after them.
LATER_VISITS = " The record also holds later visits for this, in order: {summaries}"
# Enough of a summary to recognise it inside a brief that already quotes it.
RECOGNISABLE = 60


def newer_visits(record: checks.PatientRecord) -> Dict[str, List[int]]:
    """The visits each conversation should cite alongside the one it already does.

    What the viewer flags is what is added: the visit the conversation is about, recorded before or
    within a fortnight of it. All three rules that flag a missing citation are read -- the look-back
    citing an old review, the severe presentation resting on a stable visit, and the dispatch citing
    nothing at all though its own admission is on file -- because the answer to each is the same visit.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        Segment node to the event indices to add.
    """
    wanted: Dict[str, List[int]] = {}
    findings = list(checks.check_stale_emr_links(record, checks.CohortContext()))
    findings += list(checks.check_emergency_links(record, checks.CohortContext()))
    findings += list(checks.check_emergency_visit_unlinked(record, checks.CohortContext()))
    for finding in findings:
        nodes = list(finding.nodes) + ["", "", ""]
        # A stale citation names the segment, the visit it cites and the one it should; an unlinked
        # dispatch names only the segment and its visit, so the visit is whichever node is a visit.
        segment_node = nodes[0]
        # Each of these findings names the visit the conversation should cite last, so the last node
        # that resolves to a visit is the one to add.
        by_node = {visit.node: visit for visit in record.encounters}
        newer = next((by_node[node] for node in reversed(nodes) if node in by_node), None)
        segment = next((item for item in record.segments if item.node == segment_node), None)
        if newer is None or segment is None or newer.index in segment.linked:
            continue
        wanted.setdefault(segment_node, []).append(newer.index)
    return wanted


def with_the_visit_quoted(details: str, summary: str) -> str:
    """A brief that quotes the visit, where it used to say the conversation had no visit to quote.

    Args:
        details: The brief as written.
        summary: What the visit now cited recorded.

    Returns:
        The brief with the visit's own words in place of the sentence saying there were none.
    """
    return NO_RECORD.sub(lambda _: f'"{summary}"', details, count=1)


def with_later_visits_named(details: str, summaries: List[str]) -> str:
    """A brief that names every visit the conversation cites, not only the first.

    Args:
        details: The brief as written.
        summaries: What each later visit recorded, oldest first.

    Returns:
        The brief with a sentence naming the later visits, or unchanged when there are none to name.
    """
    unnamed = [summary for summary in summaries if folded(summary)[:RECOGNISABLE] not in folded(details)]
    if not unnamed:
        return details
    sentence = LATER_VISITS.format(summaries="; ".join(f'"{_ends_in_a_stop(summary)}"'
                                                       for summary in unnamed))
    quoted = list(QUOTED_VISIT.finditer(details))
    at = quoted[0].end() if quoted else _first_sentence_end(details)
    return details[:at] + sentence + details[at:]


def _ends_in_a_stop(summary: str) -> str:
    """A summary that closes its own sentence, so the quotation needs no stop after it."""
    written = summary.strip()
    return written if written.endswith((".", "!", "?")) else f"{written}."


def _first_sentence_end(details: str) -> int:
    """Where the brief's opening sentence ends, for a brief that quotes no visit."""
    stop = details.find(". ")
    return stop + 1 if stop >= 0 else len(details)


def reground_segments(record: checks.PatientRecord, patient: Dict[str, Any], seed: Dict[str, Any],
                      tally: Counter) -> int:
    """Extend one patient's citations and briefs so each names every visit it covers.

    Args:
        record: The patient as the viewer reads them.
        patient: The patient's biodata entry, read for what each visit recorded.
        seed: The patient's session seed, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many segments changed.
    """
    to_add = newer_visits(record)
    recorded = {item.get("event_index"): str(item.get("encounter_summary") or "")
                for item in patient.get("expected_event_timeline") or []}
    dated = {visit.index: visit.days for visit in record.encounters}
    changed = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            node = checks.segment_node(patient["mrn_no"], session.get("session_id"),
                                       segment.get("segment_id"))
            linked = list(segment.get("linked_emr_event_indices") or [])
            added = [index for index in to_add.get(node, []) if index not in linked]
            if added:
                linked = sorted(set(linked + added), key=lambda index: dated.get(index, 0))
                segment["linked_emr_event_indices"] = linked
                tally["a conversation given the later visits for the same problem"] += len(added)
            if len(linked) < 2:
                changed += 1 if _quoted_at_last(segment, linked, recorded) else 0
                continue
            settled = _quoted_at_last(segment, linked, recorded) or False
            settled = _renamed(segment, linked, recorded, dated) or settled
            if settled:
                tally["a brief that named one visit of several"] += 1
            changed += 1 if added or settled else 0
    return changed


def _quoted_at_last(segment: Dict[str, Any], linked: List[int], recorded: Dict[int, str]) -> bool:
    """Put the visit's own words into a brief that says the conversation has no visit to quote."""
    summary = next((recorded[index] for index in linked if recorded.get(index)), "")
    written = str(segment.get("details") or "")
    if not summary or not NO_RECORD.search(written):
        return False
    segment["details"] = with_the_visit_quoted(written, summary)
    return True


def _renamed(segment: Dict[str, Any], linked: List[int], recorded: Dict[int, str],
             dated: Dict[int, float]) -> bool:
    """Name the later visits in one segment's brief, in the order they happened."""
    ordered = sorted((index for index in linked if recorded.get(index)),
                     key=lambda index: dated.get(index, 0))
    written = str(segment.get("details") or "")
    settled = with_later_visits_named(written, [recorded[index] for index in ordered[1:]])
    segment["details"] = settled
    return settled != written


def reground_cohort(cohort: str, dry_run: bool) -> Counter:
    """Extend every citation and brief in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was corrected.
    """
    patient_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        seed = seeds.get(patient["mrn_no"])
        if not seed:
            continue
        record = checks.build_record(patient, emr.get(patient["mrn_no"]) or [], seed)
        reground_segments(record, patient, seed, tally)
    if not dry_run:
        from data.corpus_files import write
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Gives every conversation the visits its question touches, and a brief that names them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = reground_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
