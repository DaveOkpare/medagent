"""Every planned visit is dated after the one before it.

Covers `let_a_planned_visit_be_dated_after_the_one_before_it`, and carries the invariant: in neither
cohort does a patient's planned timeline run backwards against its own numbering.

The reading that chose the date over the numbering is asserted too. The two breaks were two days
wide, between a visit written "-54 days" and one written "-8 weeks", which is the same fortnight
spelled two ways; and no re-dated visit is put inside a ward stay the record already charts.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_a_planned_visit_be_dated_after_the_one_before_it import (
    AS_A_CAUSE_IS_DATED_BEFORE_ITS_EFFECT,
    AS_A_CLINIC_VISIT_IS_MOVED_OFF_A_WARD_STAY,
    AS_THE_VISIT_IS_DATED, CHART_FILES, RECORD_FILES, WHERE_THE_PLAN_DATES_IT,
    WHERE_THE_RECORD_DATES_IT, dated, it_runs_backwards, the_plan_item_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_RECORD_WORTH_TRUSTING = 1900
A_COLLISION_MOVED_FORWARD = [(cohort, row) for cohort, rows in AS_THE_VISIT_IS_DATED.items()
                             for row in rows]
AN_ORDER_PUT_RIGHT = [(cohort, row)
                      for cohort, rows in AS_A_CAUSE_IS_DATED_BEFORE_ITS_EFFECT.items()
                      for row in rows]
A_CLINIC_VISIT_MOVED_OFF_A_BED = [(cohort, row)
                                  for cohort, rows in AS_A_CLINIC_VISIT_IS_MOVED_OFF_A_WARD_STAY.items()
                                  for row in rows]
EVERY_ROW = A_COLLISION_MOVED_FORWARD + AN_ORDER_PUT_RIGHT + A_CLINIC_VISIT_MOVED_OFF_A_BED


def the_stays_of(cohort, mrn, apart_from):
    """Every ward stay one patient's other visits occupy, as (first day, last day) ago."""
    stays = []
    for event in THE_CHARTS[cohort][mrn]:
        at = event["metadata"]["event_index"]
        nights = event.get("length_of_stay_days")
        admitted = days_ago(event["metadata"].get(WHERE_THE_RECORD_DATES_IT))
        if at == apart_from or not nights or admitted is None:
            continue
        stays.append((admitted, admitted - (nights - 1)))
    return stays


def test_the_audit_reads_the_records_rather_than_finding_none():
    counted = sum(len(records) for records in THE_RECORDS.values())
    assert counted >= A_RECORD_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_planned_timeline_runs_backwards_against_its_own_numbering(cohort):
    adrift = [(record["mrn_no"], it_runs_backwards(record)) for record in THE_RECORDS[cohort]
              if it_runs_backwards(record)]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_record_dates_each_visit_where_its_own_plan_does(cohort):
    """The audit reads the plan as authoritative, so a date has to be written in both places."""
    chart = THE_CHARTS[cohort]
    adrift = []
    for record in THE_RECORDS[cohort]:
        for item in record.get("expected_event_timeline") or []:
            event = the_visit_at(chart.get(record["mrn_no"]) or [], item["event_index"])
            if event is None:
                continue
            if event["metadata"].get(WHERE_THE_RECORD_DATES_IT) != item.get(
                    WHERE_THE_PLAN_DATES_IT):
                adrift.append((record["mrn_no"], item["event_index"]))
    assert adrift == []


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_visit_is_already_dated_the_new_way(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    item = the_plan_item_at(record, row.at)
    assert dated(event, item, row) is False
    assert item[WHERE_THE_PLAN_DATES_IT] == row.instead
    assert event["metadata"][WHERE_THE_RECORD_DATES_IT] == row.instead


@pytest.mark.parametrize("cohort, row", A_COLLISION_MOVED_FORWARD,
                         ids=lambda row: getattr(row, "mrn", row))
def test_every_re_dated_visit_moved_forward_and_not_far(cohort, row):
    """A coarse offset colliding with an exact one is days wide, not weeks."""
    assert days_ago(row.instead) < days_ago(row.was)
    assert days_ago(row.was) - days_ago(row.instead) <= 14


@pytest.mark.parametrize("cohort, row", AN_ORDER_PUT_RIGHT,
                         ids=lambda row: getattr(row, "mrn", row))
def test_every_cause_now_predates_the_visit_it_caused(cohort, row):
    """A cause dated after its effect moves back behind it, and stays behind the visit before."""
    assert days_ago(row.instead) > days_ago(row.was)
    numbered = sorted((event["metadata"]["event_index"],
                       days_ago(event["metadata"][WHERE_THE_RECORD_DATES_IT]))
                      for event in THE_CHARTS[cohort][row.mrn])
    moved = days_ago(row.instead)
    # the visit it now follows is older than it, and every visit numbered after it is newer
    before = max((when for at, when in numbered if at < row.at), default=None)
    after = max((when for at, when in numbered if at > row.at), default=None)
    assert before is None or before > moved, (row.mrn, before, moved)
    assert after is None or after < moved, (row.mrn, after, moved)


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_no_re_dated_visit_lands_inside_a_ward_stay_of_its_own_record(cohort, row):
    """Re-dating a visit into an admission would put two encounters in one bed."""
    when = days_ago(row.instead)
    for admitted, discharged in the_stays_of(cohort, row.mrn, row.at):
        assert not discharged <= when <= admitted, (row.mrn, row.at, when, admitted, discharged)


def test_a_timeline_running_backwards_is_found_by_its_own_offsets():
    record = {"expected_event_timeline": [{"event_index": 1, WHERE_THE_PLAN_DATES_IT: "-2 months"},
                                          {"event_index": 2, WHERE_THE_PLAN_DATES_IT: "-54 days"},
                                          {"event_index": 3, WHERE_THE_PLAN_DATES_IT: "-8 weeks"}]}
    assert it_runs_backwards(record) == ((2, 3),)
    record["expected_event_timeline"][2][WHERE_THE_PLAN_DATES_IT] = "-7 weeks"
    assert it_runs_backwards(record) == ()


def test_an_offset_nobody_can_read_is_skipped_rather_than_guessed_at():
    record = {"expected_event_timeline": [{"event_index": 1, WHERE_THE_PLAN_DATES_IT: "-2 months"},
                                          {"event_index": 2, WHERE_THE_PLAN_DATES_IT: "today"},
                                          {"event_index": 3, WHERE_THE_PLAN_DATES_IT: "-1 month"}]}
    assert it_runs_backwards(record) == ()


def test_a_date_is_written_once_and_then_left_alone():
    row = AS_THE_VISIT_IS_DATED["train"][0]
    event = {"metadata": {WHERE_THE_RECORD_DATES_IT: row.was}}
    item = {WHERE_THE_PLAN_DATES_IT: row.was}
    assert dated(event, item, row) is True
    assert item[WHERE_THE_PLAN_DATES_IT] == row.instead
    assert event["metadata"][WHERE_THE_RECORD_DATES_IT] == row.instead
    assert dated(event, item, row) is False


def test_a_visit_dated_neither_way_is_refused():
    row = AS_THE_VISIT_IS_DATED["train"][0]
    with pytest.raises(ValueError, match="neither of them"):
        dated({"metadata": {WHERE_THE_RECORD_DATES_IT: "-3 years"}},
              {WHERE_THE_PLAN_DATES_IT: "-3 years"}, row)


def test_no_clinic_visit_sits_inside_a_ward_stay_of_its_own_record():
    """Nothing is listed to move off a bed, because no outpatient visit sits on one.

    PT000291 read like the exception -- an outpatient review at 91 days against a five-day
    admission "-3 months" later -- until the offsets were parsed: three coarse months is 90 days
    here, so the review is the day before the admission and not inside it. A row belongs in this
    roster when a cohort scan finds a clinic visit whose own record has it in a bed, and the test
    below is what such a row would have to satisfy.
    """
    assert A_CLINIC_VISIT_MOVED_OFF_A_BED == []
    for cohort, row in A_CLINIC_VISIT_MOVED_OFF_A_BED:
        was = days_ago(row.was)
        assert days_ago(row.instead) != was
        assert any(discharged <= was <= admitted
                   for admitted, discharged in the_stays_of(cohort, row.mrn, row.at)), row.mrn
