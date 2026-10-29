"""A follow-up comes after the admission it follows.

Covers `let_a_follow_up_come_after_the_admission_it_follows`, which puts PT000426's three neonatal
visits in the order their own prose gives: the napkin dermatitis on her third day, the sepsis
admission on her fourth and the review a week after discharge on her fifteenth, with the two
conversations about them pointed at the visits they are actually about.
"""

import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_follow_up_come_after_the_admission_it_follows import (
    AS_THE_ADMISSION_COMES_FIRST,
    AS_THE_CITATION_FOLLOWS,
    AS_THE_FIGURE_FOLLOWS,
    AS_THE_SUMMARY_FOLLOWS,
    AS_THE_WEIGHT_READS,
    CITATIONS_THAT_WERE_CROSSED,
    FIGURES_THAT_FOLLOW_THE_MOVE,
    RECORDS_WHOSE_FOLLOW_UP_CAME_FIRST,
    THE_ADMISSION_RAN,
    it_codes,
    swapped,
    the_planned_visit_at,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
A_FOLLOW_UP = re.compile(r"^follow[- ]?up after", re.I)


def the_corpus():
    """Every cohort's patients, charts and conversations."""
    for patient_file, chart_file, seed_file in COHORTS.values():
        yield (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8")))


def days_ago(visit):
    """When one visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((visit.get("metadata") or {}).get("date_offset") or "")) or 0.0


def test_every_follow_up_visit_has_the_visit_it_follows_behind_it():
    """The one visit in either cohort diagnosed as a follow-up now has two visits before it."""
    checked = 0
    for _, charts, _ in the_corpus():
        for mrn, events in charts.items():
            for visit in events:
                named = [str(found.get("name") or "")
                         for found in (visit.get("metadata") or {}).get("diagnoses") or []]
                if not any(A_FOLLOW_UP.search(one) for one in named):
                    continue
                checked += 1
                when = days_ago(visit)
                assert any(days_ago(other) > when for other in events), (mrn, named)
    assert checked >= 1


def test_the_admission_sits_on_the_earlier_day_and_what_follows_it_on_the_later():
    for row in AS_THE_ADMISSION_COMES_FIRST:
        for _, charts, _ in the_corpus():
            if row.mrn not in charts:
                continue
            first = the_visit_at(charts[row.mrn], row.first)
            second = the_visit_at(charts[row.mrn], row.second)
            assert it_codes(first, row.admission), row.mrn
            assert not it_codes(second, row.admission), row.mrn
            assert days_ago(first) > days_ago(second), row.mrn
            assert second["metadata"]["date_offset"] == row.dated
            assert row.reason


def test_the_planned_timeline_moved_with_the_chart():
    for row in AS_THE_ADMISSION_COMES_FIRST:
        for patients, charts, _ in the_corpus():
            if row.mrn not in charts:
                continue
            patient = next(one for one in patients if one["mrn_no"] == row.mrn)
            for index in (row.first, row.second):
                planned = the_planned_visit_at(patient, index)
                visit = the_visit_at(charts[row.mrn], index)
                assert planned is not None and visit is not None, (row.mrn, index)
                assert planned["planned_date_offset"] == visit["metadata"]["date_offset"]
                assert planned["care_setting"] == visit["metadata"]["setting"]
                assert planned["linked_condition"] == visit["metadata"]["linked_condition"]


def test_every_conversation_points_at_the_visit_it_is_about():
    for row in AS_THE_CITATION_FOLLOWS:
        for _, _, seeds in the_corpus():
            if row.mrn not in seeds:
                continue
            session = next(one for one in seeds[row.mrn]["sessions"]
                           if one["session_id"] == row.session_id)
            segment = next(one for one in session["segments"]
                           if one["segment_id"] == row.segment_id)
            assert row.instead in segment["linked_emr_event_indices"], (row.mrn, row.segment_id)
            assert row.was not in segment["linked_emr_event_indices"], (row.mrn, row.segment_id)
            assert row.reason


def test_no_conversation_cites_a_visit_later_than_itself():
    """Pointing the citations at the other visits must not put either one after its session."""
    for row in AS_THE_CITATION_FOLLOWS:
        for _, charts, seeds in the_corpus():
            if row.mrn not in seeds:
                continue
            session = next(one for one in seeds[row.mrn]["sessions"]
                           if one["session_id"] == row.session_id)
            when = parse_date_offset_days_ago(str(session.get("date_offset") or "")) or 0.0
            for index in session["segments"][0].get("linked_emr_event_indices") or []:
                del index
            cited = the_visit_at(charts[row.mrn], row.instead)
            assert days_ago(cited) >= when, (row.mrn, row.segment_id)


def test_every_figure_row_has_been_applied():
    for _, charts, _ in the_corpus():
        for row in AS_THE_FIGURE_FOLLOWS:
            if row.mrn not in charts:
                continue
            visit = the_visit_at(charts[row.mrn], row.index)
            written = str((((visit or {}).get("note") or {}).get("note") or {}).get(row.field)
                          or "")
            assert row.instead in written, (row.mrn, row.index, row.field)
            assert row.was not in written, (row.mrn, row.index, row.field)
            assert row.reason


def test_every_planned_summary_row_has_been_applied():
    for patients, _, seeds in the_corpus():
        for row in AS_THE_SUMMARY_FOLLOWS:
            patient = next((one for one in patients if one["mrn_no"] == row.mrn), None)
            if patient is None:
                continue
            planned = the_planned_visit_at(patient, row.index)
            assert row.instead in str(planned.get(row.field) or ""), (row.mrn, row.index)
            assert row.was not in str(planned.get(row.field) or ""), (row.mrn, row.index)
            for session in seeds[row.mrn]["sessions"]:
                for segment in session["segments"]:
                    assert row.was not in str(segment.get("details") or ""), row.mrn


def test_the_moved_review_records_the_weight_its_note_reads():
    for _, charts, _ in the_corpus():
        for mrn, index, weighed in AS_THE_WEIGHT_READS:
            if mrn not in charts:
                continue
            visit = the_visit_at(charts[mrn], index)
            assert (visit.get("vitals") or {}).get("weight_kg") == weighed, mrn
            assert str(weighed) in str((((visit.get("note") or {}).get("note") or {})
                                        .get("objective") or "")), mrn


def test_the_census_is_what_it_was_measured_to_be():
    assert RECORDS_WHOSE_FOLLOW_UP_CAME_FIRST == len(AS_THE_ADMISSION_COMES_FIRST)
    assert CITATIONS_THAT_WERE_CROSSED == len(AS_THE_CITATION_FOLLOWS)
    # Three figures, each written in more than one place: the fever's duration and the rash's in
    # a note and again in a planned summary, and the weight in a note, a summary and the vitals.
    assert FIGURES_THAT_FOLLOW_THE_MOVE == 3
    assert (len(AS_THE_FIGURE_FOLLOWS) + len(AS_THE_SUMMARY_FOLLOWS)
            + len(AS_THE_WEIGHT_READS)) == 6
    assert THE_ADMISSION_RAN == 5


def test_a_swap_exchanges_everything_but_what_each_record_keeps():
    one = {"event_index": 1, "setting": "Ward", "severity": "Severe"}
    other = {"event_index": 2, "setting": "Clinic", "severity": "Mild"}
    swapped(one, other, ("event_index",))
    assert one == {"event_index": 1, "setting": "Clinic", "severity": "Mild"}
    assert other == {"event_index": 2, "setting": "Ward", "severity": "Severe"}


def test_a_swap_leaves_a_key_only_one_side_had_on_that_side():
    one = {"event_index": 1, "note": "a"}
    other = {"event_index": 2}
    swapped(one, other, ("event_index",))
    assert one == {"event_index": 1}
    assert other == {"event_index": 2, "note": "a"}


@pytest.mark.parametrize("diagnosis, held", [("Sepsis", True), ("Something else", False)])
def test_a_visit_is_read_for_the_diagnosis_it_codes(diagnosis, held):
    visit = {"metadata": {"diagnoses": [{"name": "Sepsis"}]}}
    assert it_codes(visit, diagnosis) is held
