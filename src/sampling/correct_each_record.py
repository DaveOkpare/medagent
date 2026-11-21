"""Run one per-record correction over both cohorts and the evaluation pilot's copies.

A pass that mends a visit needs the same plumbing every time: read each cohort's patients and charts,
hand a correction one patient with their visits, write back what changed, and carry the same
correction into the pilot extract, which holds its own copy of forty held-out records. This is that
plumbing, written once, so a pass states only what it corrects.

Usage:
    from sampling.correct_each_record import correct_each_record, tallied
"""

import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from data.corpus_files import read, write
from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Dict[str, tuple] = {"train": ("patients.json", "emr.json"),
                                  "eval": ("patient_eval.json", "emr_eval.json")}

# What a correction does to one record, in place: it is given the patient and their visits and says
# how many things it changed, by reason.
RecordCorrection = Callable[[Dict[str, Any], List[Dict[str, Any]]], Mapping[str, int]]


def tallied(*tallies: Mapping[str, int]) -> Dict[str, int]:
    """Add several tallies of corrections into one.

    Args:
        tallies: Counts by reason.

    Returns:
        The summed counts, with the reasons that counted nothing left out.
    """
    total: Counter = Counter()
    for tally in tallies:
        total.update(tally)
    return {reason: count for reason, count in total.items() if count}


def correct_each_record(correct: RecordCorrection, dry_run: bool,
                        data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Apply a correction to every record of both cohorts and to the pilot extract.

    Args:
        correct: The correction; it must change a record it has already corrected by nothing.
        dry_run: When set, report without writing.
        data_dir: Where the corpus files are; the pilot extract is only followed from the real one.

    Returns:
        The tally of what changed, by cohort, and the count of things changed in the pilot extract.
    """
    report: Dict[str, Any] = {}
    for cohort, (patients_file, charts_file) in COHORT_FILES.items():
        patients = read(data_dir / patients_file)
        charts = read(data_dir / charts_file)
        tally = tallied(*(correct(patient, charts.get(patient["mrn_no"]) or [])
                          for patient in patients))
        if tally and not dry_run:
            write(data_dir / charts_file, charts)
            write(data_dir / patients_file, patients)
        report[cohort] = tally
    if data_dir == DATA_DIR:
        report["pilot extract"] = follow_into_the_pilot_extract(
            lambda patient, visits: sum(correct(patient, visits).values()), dry_run)
    return report


def rewritten_throughout(holder: Any, rewrite: Callable[[str], str],
                         skip: Tuple[str, ...] = ("lab_results",)) -> int:
    """Rewrite every passage inside a record, leaving the keys named in `skip` alone.

    Args:
        holder: Any part of a record, corrected in place.
        rewrite: What a passage becomes; it must return a passage it has already rewritten unchanged.
        skip: Keys whose contents are not prose, so are not rewritten.

    Returns:
        How many passages changed.
    """
    if isinstance(holder, dict):
        entries: Iterable = list(holder.items())
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    changed = 0
    for key, value in entries:
        if key in skip:
            continue
        if isinstance(value, str):
            settled = rewrite(value)
            if settled != value:
                holder[key] = settled
                changed += 1
        else:
            changed += rewritten_throughout(value, rewrite, skip)
    return changed


def the_timeline_entry(patient: Dict[str, Any], visit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The planned-timeline entry for one visit, by its event index.

    Args:
        patient: The patient, whose timeline is read.
        visit: The visit.

    Returns:
        The entry, or `None` when the timeline has none for that visit.
    """
    index = (visit.get("metadata") or {}).get("event_index")
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)


def rewritten_in_the_visit_and_its_plan(patient: Dict[str, Any], visit: Dict[str, Any],
                                        rewrite: Callable[[str], str]) -> int:
    """Rewrite the prose of one visit and of its planned-timeline entry, in place.

    A figure or a phrase is stated in the note and again in the timeline's summary and highlights,
    and a correction made in one leaves the other quoting what the record no longer says.

    Args:
        patient: The patient, whose timeline is corrected in place.
        visit: The visit, whose prose is corrected in place.
        rewrite: What a passage becomes.

    Returns:
        How many passages changed.
    """
    changed = rewritten_throughout(visit, rewrite)
    entry = the_timeline_entry(patient, visit)
    return changed + (rewritten_throughout(entry, rewrite) if entry else 0)


# One sentence to rewrite: the record number and event index of the visit, what it says, what it should say.
HandRow = Tuple[str, int, str, str]


def as_the_corpus_spells_it(sentence: str) -> "re.Pattern[str]":
    """A pattern matching a sentence whatever space and hyphen the corpus wrote in it.

    The corpus writes a figure's unit after a narrow no-break space and its compound words with a
    non-breaking hyphen, inconsistently, so a row typed with plain ones would miss.

    Args:
        sentence: The sentence as typed, with plain spaces and hyphens.

    Returns:
        A pattern that matches it with any of the corpus's spaces and hyphens.
    """
    spaced = re.escape(sentence).replace(r"\ ", "[\u202f\u00a0 ]").replace(r"\-", "[\u2011-]")
    return re.compile(spaced)


def rewritten_by_hand(patient: Dict[str, Any], visit: Dict[str, Any], rows: Iterable[HandRow],
                      include_timeline: bool = False) -> int:
    """Rewrite the sentences a roster names in one visit's note, in place.

    Args:
        patient: The patient, whose timeline is rewritten too where `include_timeline` is set.
        visit: The visit, corrected in place.
        rows: The roster of sentences, by record and visit.
        include_timeline: Whether the visit's planned-timeline entry quotes the sentence too.

    Returns:
        How many passages changed.
    """
    metadata = visit.get("metadata") or {}
    changed = 0
    for mrn, event_index, was, now in rows:
        if (mrn, event_index) != (metadata.get("mrn_no"), metadata.get("event_index")):
            continue
        rewrite = lambda passage, was=as_the_corpus_spells_it(was), now=now: was.sub(lambda _: now, passage)
        holders = [visit.get("note")] + ([the_timeline_entry(patient, visit)] if include_timeline else [])
        changed += sum(rewritten_throughout(holder, rewrite) for holder in holders if holder)
    return changed
