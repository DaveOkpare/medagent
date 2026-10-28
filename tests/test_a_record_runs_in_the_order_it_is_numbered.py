"""Every visit is dated after the one numbered before it.

Covers `let_a_record_run_in_the_order_it_is_numbered`, and carries the audit itself: in neither
cohort does a record number a visit after another and date it earlier, and every plan names the
date its record does.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_record_run_in_the_order_it_is_numbered import (
    AS_THE_VISIT_IS_DATED, COHORT_FILES, dated, the_visit_at, the_visits_dated_out_of_order)

THE_RECORDS = {cohort: json.loads((DATA_DIR / seeds).read_text(encoding="utf-8"))
               for cohort, (seeds, _) in COHORT_FILES.items()}
THE_CHARTS = {cohort: json.loads((DATA_DIR / chart).read_text(encoding="utf-8"))
              for cohort, (_, chart) in COHORT_FILES.items()}
A_RECORD_WORTH_TRUSTING = {"train": 500, "eval": 200}


def the_date_is_readable(event):
    """Whether one visit carries a date this audit can order it by."""
    return parse_date_offset_days_ago(
        (event.get("metadata") or {}).get("date_offset") or "") is not None


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_records_rather_than_finding_none(cohort):
    read = [mrn for mrn, events in THE_CHARTS[cohort].items()
            if sum(the_date_is_readable(event) for event in events) >= 2]
    assert len(read) >= A_RECORD_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_record_dates_a_later_visit_earlier(cohort):
    adrift = [(mrn, pair) for mrn, events in THE_CHARTS[cohort].items()
              for pair in the_visits_dated_out_of_order(events)]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_plan_names_the_date_its_record_does(cohort):
    chart = THE_CHARTS[cohort]
    adrift = []
    for patient in THE_RECORDS[cohort]:
        for entry in patient.get("expected_event_timeline") or []:
            event = the_visit_at(chart.get(patient["mrn_no"]) or [], entry.get("event_index"))
            if event is None:
                continue
            if entry.get("planned_date_offset") != (event.get("metadata") or {}).get("date_offset"):
                adrift.append((patient["mrn_no"], entry.get("event_index")))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_VISIT_IS_DATED))
def test_every_measured_visit_already_reads_its_new_date(cohort):
    chart, records = THE_CHARTS[cohort], THE_RECORDS[cohort]
    by_record = {patient["mrn_no"]: patient for patient in records}
    assert all(dated(the_visit_at(chart.get(row.mrn) or [], row.at), by_record[row.mrn], row)
               is False for row in AS_THE_VISIT_IS_DATED[cohort])


def test_a_record_running_in_order_reports_no_pair():
    events = [{"metadata": {"event_index": 1, "date_offset": "-2 months"}},
              {"metadata": {"event_index": 2, "date_offset": "-8 weeks"}},
              {"metadata": {"event_index": 3, "date_offset": "-7 weeks"}}]
    assert the_visits_dated_out_of_order(events) == []


def test_a_visit_dated_after_the_one_numbered_next_is_reported():
    events = [{"metadata": {"event_index": 1, "date_offset": "-2 months"}},
              {"metadata": {"event_index": 2, "date_offset": "-54 days"}},
              {"metadata": {"event_index": 3, "date_offset": "-8 weeks"}}]
    assert the_visits_dated_out_of_order(events) == [(2, 3)]


def test_two_visits_on_one_date_are_not_out_of_order():
    events = [{"metadata": {"event_index": 1, "date_offset": "-8 weeks"}},
              {"metadata": {"event_index": 2, "date_offset": "-8 weeks"}}]
    assert the_visits_dated_out_of_order(events) == []


def test_a_visit_with_no_readable_date_is_left_out():
    events = [{"metadata": {"event_index": 1, "date_offset": "Not stated"}},
              {"metadata": {"event_index": 2, "date_offset": "-8 weeks"}}]
    assert the_visits_dated_out_of_order(events) == []


def test_a_visit_dated_neither_way_is_refused():
    row = AS_THE_VISIT_IS_DATED["train"][0]
    event = {"metadata": {"event_index": row.at, "date_offset": "-3 months"}}
    with pytest.raises(ValueError, match="is dated"):
        dated(event, {"expected_event_timeline": []}, row)


def test_the_plan_follows_the_date_the_record_moves_to():
    row = AS_THE_VISIT_IS_DATED["train"][0]
    event = {"metadata": {"event_index": row.at, "date_offset": row.was}}
    patient = {"expected_event_timeline": [
        {"event_index": row.at, "planned_date_offset": row.was}]}
    assert dated(event, patient, row) is True
    assert patient["expected_event_timeline"][0]["planned_date_offset"] == row.instead


def test_the_new_date_lands_inside_the_gap_its_neighbours_leave():
    """Fifty-eight days ago is after a visit sixty days back and before one fifty-six days back."""
    for row in AS_THE_VISIT_IS_DATED["train"]:
        assert row.instead == "-58 days"
