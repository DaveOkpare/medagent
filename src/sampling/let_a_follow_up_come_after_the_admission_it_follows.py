"""
Puts one record's follow-up after the admission it follows.

PT000426 is eighteen days old and her chart holds three visits: a napkin dermatitis on the third
day of her life, a review "about one week after discharge from the newborn unit where she was
treated for sepsis" on the fourth, and the sepsis admission itself on the fifth. The follow-up
comes a day before the admission it follows, its assessment reasons from "her exposure to
gentamicin during the previous admission", and the two conversations about those visits are
crossed the same way: the one whose subject is the past hospital admission walks through the
review, and the one whose subject is the suspected sepsis walks through the admission.

Neither the prose nor the date settles this alone, which is why it was left when the rest of the
recalled-admission class was repaired. What settles it is the order: the admission takes the
fourth day and the review takes the day the discharge plan it quotes puts it on. The admission
narrative runs five days and discharges her on the fifth, so a review one week after discharge is
the fifteenth day of her life, three days before today -- and the session that walks through it is
three days old, which is why that is the day it takes rather than a later one.

Three figures follow the move. The admission says the fever, the poor feeding and the reduced
activity had run "for three days", which would have them starting on her first day and running
through the dermatitis visit that records no fever and good feeding; on the fourth day they had
run for one. The review records a weight of 3.2 kg "representing a gain back above her birth
weight" when the discharge five days earlier weighed her at 3.5 kg: a week of feeding well is a
steady gain, not a loss, so it reads 3.8 kg. And the dermatitis visit's own planned summary dates
the rash to five days where its note dates it to two, which is the figure a three-day-old can
have.

The two conversations swap the visits they cite, and nothing in their briefs changes: each quotes
its visit's planned summary word for word, and the summaries move with the visits.

Usage:
    python src/sampling/let_a_follow_up_come_after_the_admission_it_follows.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# What a visit keeps when its contents move to another slot: which visit it is, and when.
A_VISIT_KEEPS = ("event_index", "mrn_no", "date_offset")
A_PLANNED_VISIT_KEEPS = ("event_index", "planned_date_offset")

# What was measured, as the docstring sets it out. A re-run finds nothing.
RECORDS_WHOSE_FOLLOW_UP_CAME_FIRST = 1
CITATIONS_THAT_WERE_CROSSED = 2
FIGURES_THAT_FOLLOW_THE_MOVE = 3
THE_ADMISSION_RAN = 5


class AsTheAdmissionComesFirst(NamedTuple):
    """Two visits whose contents sit in each other's day, and the day the later one takes.

    Attributes:
        mrn: The patient.
        first: The index that should hold the admission.
        second: The index that should hold the visit that follows it.
        admission: The diagnosis that names the admission, which is how the pass settles.
        dated: The date offset the second visit takes.
        reason: Why.
    """

    mrn: str
    first: int
    second: int
    admission: str
    dated: str
    reason: str


class AsTheCitationFollows(NamedTuple):
    """One conversation and the visit it is actually about."""

    mrn: str
    session_id: str
    segment_id: str
    was: int
    instead: int
    reason: str


class AsTheFigureFollows(NamedTuple):
    """One passage a moved visit makes wrong, in the note and wherever the corpus repeats it."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str
    reason: str


AS_THE_ADMISSION_COMES_FIRST: Tuple[AsTheAdmissionComesFirst, ...] = (
    AsTheAdmissionComesFirst(
        "PT000426", 2, 3, "Neonatal sepsis with septic shock", "-3 days",
        "the review quotes a discharge it comes a day before, and reasons from the gentamicin"
        " that admission gave her"),
)

AS_THE_CITATION_FOLLOWS: Tuple[AsTheCitationFollows, ...] = (
    AsTheCitationFollows(
        "PT000426", "S-001", "SEG-01", 2, 3,
        "its subject is the past hospital admission, and its brief quotes the review"),
    AsTheCitationFollows(
        "PT000426", "S-002", "SEG-02", 3, 2,
        "its subject is the suspected sepsis, and its brief quotes the admission"),
)

AS_THE_FIGURE_FOLLOWS: Tuple[AsTheFigureFollows, ...] = (
    AsTheFigureFollows(
        "PT000426", 2, "hospital_course_narrative",
        "poor feeding and reduced activity for three days",
        "poor feeding and reduced activity for one day",
        "three days would start them on her first, through a visit that records no fever"),
    AsTheFigureFollows(
        "PT000426", 3, "objective",
        "Weight is 3.2 kg, representing a gain back above her birth weight",
        "Weight is 3.8 kg, a steady gain since discharge",
        "the discharge five days earlier weighed her at 3.5 kg"),
)

# The same two figures as the planned timeline states them, which the briefs quote word for word.
AS_THE_SUMMARY_FOLLOWS: Tuple[AsTheFigureFollows, ...] = (
    AsTheFigureFollows(
        "PT000426", 2, "encounter_summary",
        "poor feeding and reduced activity for 3 days",
        "poor feeding and reduced activity for 1 day",
        "the same three days"),
    AsTheFigureFollows(
        "PT000426", 3, "encounter_summary",
        "weight gain back above birth weight",
        "steady weight gain since discharge",
        "the same weight"),
    AsTheFigureFollows(
        "PT000426", 1, "encounter_summary",
        "a red sore rash in the nappy area for 5 days",
        "a red sore rash in the nappy area for 2 days",
        "her own note dates it to two days, and on her third day of life five is not available"),
)

# The weight the moved review records, which its own note now reads in words.
AS_THE_WEIGHT_READS: Tuple[Tuple[str, int, float], ...] = (("PT000426", 3, 3.8),)


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_planned_visit_at(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One entry of a planned timeline, found by the index it numbers itself with."""
    return next((planned for planned in patient.get("expected_event_timeline") or []
                 if planned.get("event_index") == index), None)


def it_codes(visit: Dict[str, Any], diagnosis: str) -> bool:
    """Whether one visit carries a given coded diagnosis.

    Args:
        visit: The encounter.
        diagnosis: The diagnosis name to look for.

    Returns:
        Whether the visit codes it.
    """
    return any(str(found.get("name") or "") == diagnosis
               for found in (visit.get("metadata") or {}).get("diagnoses") or [])


def swapped(one: Dict[str, Any], other: Dict[str, Any], kept: Tuple[str, ...]) -> None:
    """Exchange the contents of two records in place, leaving the keys each one keeps.

    Args:
        one: The first record, changed in place.
        other: The second record, changed in place.
        kept: The keys that stay where they are.
    """
    held = {name: (one.get(name), other.get(name)) for name in kept}
    first, second = dict(one), dict(other)
    one.clear()
    one.update(second)
    other.clear()
    other.update(first)
    for name, (mine, theirs) in held.items():
        if mine is None:
            one.pop(name, None)
        else:
            one[name] = mine
        if theirs is None:
            other.pop(name, None)
        else:
            other[name] = theirs


def the_order_settled(patient: Dict[str, Any], events: Any,
                      row: AsTheAdmissionComesFirst) -> bool:
    """Put the admission on the earlier of two days and what follows it on the later, in place.

    The visit keeps its own index and its own day; its contents move. The following visit is then
    dated where the discharge it quotes puts it.

    Args:
        patient: The patient, whose planned timeline moves with the chart.
        events: Their visits, corrected in place.
        row: The reading by hand.

    Returns:
        Whether anything moved.

    Raises:
        ValueError: If either visit is no longer in the chart or the timeline.
    """
    first, second = the_visit_at(events, row.first), the_visit_at(events, row.second)
    planned_first = the_planned_visit_at(patient, row.first)
    planned_second = the_planned_visit_at(patient, row.second)
    if None in (first, second, planned_first, planned_second):
        msg = f"{row.mrn} no longer holds visits {row.first} and {row.second}"
        raise ValueError(msg)
    if it_codes(first, row.admission):
        return False
    swapped(first["metadata"], second["metadata"], A_VISIT_KEEPS)
    swapped(first, second, ("metadata",))
    swapped(planned_first, planned_second, A_PLANNED_VISIT_KEEPS)
    second["metadata"]["date_offset"] = row.dated
    planned_second["planned_date_offset"] = row.dated
    return True


def the_citation_settled(record: Dict[str, Any], row: AsTheCitationFollows) -> bool:
    """Point one conversation at the visit it is about, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the citation changed.
    """
    for session in record.get("sessions") or []:
        if session.get("session_id") != row.session_id:
            continue
        for segment in session.get("segments") or []:
            if segment.get("segment_id") != row.segment_id:
                continue
            cites: List[int] = list(segment.get("linked_emr_event_indices") or [])
            if row.was not in cites:
                return False
            segment["linked_emr_event_indices"] = [row.instead if one == row.was else one
                                                   for one in cites]
            return True
    return False


def the_figure_settled(holder: Dict[str, Any], row: AsTheFigureFollows) -> bool:
    """Settle one passage of a note or a planned summary, in place.

    Args:
        holder: The note's fields or the planned visit, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the passage changed.
    """
    written = str(holder.get(row.field) or "")
    if not written:
        return False
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        return False
    holder[row.field] = settled
    return True


def the_quotation_settled(record: Dict[str, Any], row: AsTheFigureFollows) -> int:
    """Settle the same passage wherever a brief quotes the summary it came from, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The reading by hand.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            settled = the_passage_settled(written, row.was, row.instead)
            if written and settled != written:
                segment["details"] = settled
                changed += 1
    return changed


def the_weight_settled(events: Any, mrn: str, index: int, weighed: float) -> bool:
    """Record on a moved visit the weight its own note now reads, in place.

    Args:
        events: The patient's visits, corrected in place.
        mrn: The patient, for the message.
        index: The visit.
        weighed: The weight in kilograms.

    Returns:
        Whether the recorded weight changed.

    Raises:
        ValueError: If the chart no longer holds the visit.
    """
    visit = the_visit_at(events, index)
    if visit is None:
        msg = f"{mrn} holds no visit {index}"
        raise ValueError(msg)
    vitals = visit.get("vitals") or {}
    if vitals.get("weight_kg") == weighed:
        return False
    vitals["weight_kg"] = weighed
    visit["vitals"] = vitals
    return True


def _notes_of(visit: Dict[str, Any]) -> Dict[str, Any]:
    """The written note of one visit, or an empty one where it holds none."""
    note = (visit.get("note") or {}).get("note")
    return note if isinstance(note, dict) else {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's follow-ups after the admissions they follow."""
    patient_file, chart_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted = {"visits put in the order their own prose gives": 0,
               "conversations pointed at the visit they are about": 0,
               "figures that followed the move": 0,
               "briefs quoting a figure that followed": 0}
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    for row in AS_THE_ADMISSION_COMES_FIRST:
        if row.mrn not in by_mrn or row.mrn not in charts:
            continue
        counted["visits put in the order their own prose gives"] += the_order_settled(
            by_mrn[row.mrn], charts[row.mrn], row)
    for row in AS_THE_CITATION_FOLLOWS:
        if row.mrn in seeds:
            counted["conversations pointed at the visit they are about"] += the_citation_settled(
                seeds[row.mrn], row)
    for row in AS_THE_FIGURE_FOLLOWS:
        if row.mrn not in charts:
            continue
        visit = the_visit_at(charts[row.mrn], row.index)
        if visit is not None:
            counted["figures that followed the move"] += the_figure_settled(
                _notes_of(visit), row)
    for row in AS_THE_SUMMARY_FOLLOWS:
        if row.mrn not in by_mrn:
            continue
        planned = the_planned_visit_at(by_mrn[row.mrn], row.index)
        if planned is not None:
            counted["figures that followed the move"] += the_figure_settled(planned, row)
        if row.mrn in seeds:
            counted["briefs quoting a figure that followed"] += the_quotation_settled(
                seeds[row.mrn], row)
    for mrn, index, weighed in AS_THE_WEIGHT_READS:
        if mrn in charts:
            counted["figures that followed the move"] += the_weight_settled(
                charts[mrn], mrn, index, weighed)
    if not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let a follow-up come after the admission it follows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
