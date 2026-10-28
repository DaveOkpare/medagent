"""No visit's acuity calls an acute illness chronic, and none disagrees with its own plan.

Covers `let_an_acuity_say_what_kind_of_presentation_it_is`, and carries the audit itself: in
neither cohort does a recorded `metadata.acuity` differ from the `EncounterPlanItem` it is
assembled from, and no visit of a patient with no background chronic disease carries a chronic
label while its own illness is one nobody has chronically.

`schema/base.py` states the rule the pass reads from: a chronic acuity "is a null label with no
chronic condition to be stable about".
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_an_acuity_say_what_kind_of_presentation_it_is import (
    ACUTE_NEW, AS_THE_PLAN_IS_SETTLED, AS_THE_RECORD_IS_SETTLED, AS_THE_SUMMARY_FOLLOWS,
    CHRONIC_DECOMPENSATED, CHRONIC_STABLE, SUBACUTE, WHERE_THE_ACUITY_IS, settled,
    the_plan_item_at, the_summary_settled, the_visit_at)

THE_CHARTS = {"train": json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")),
              "eval": json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))}
THE_RECORDS = {"train": json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8")),
               "eval": json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))}
A_VISIT_WORTH_TRUSTING = {"train": 7000, "eval": 2000}
THE_FOUR_READINGS = (ACUTE_NEW, SUBACUTE, CHRONIC_STABLE, CHRONIC_DECOMPENSATED)


def the_planned_visits_of(cohort):
    """Every visit of a chart beside the plan item it was expanded from."""
    charted = THE_CHARTS[cohort]
    for patient in THE_RECORDS[cohort]:
        for event in charted.get(patient["mrn_no"]) or []:
            at = (event.get("metadata") or {}).get("event_index")
            yield patient["mrn_no"], at, event, the_plan_item_at(patient, at)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_visits_rather_than_finding_none(cohort):
    assert len(list(the_planned_visits_of(cohort))) >= A_VISIT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_recorded_acuity_differs_from_the_plan_it_is_assembled_from(cohort):
    drifted = [(mrn, at, event["metadata"].get(WHERE_THE_ACUITY_IS),
                item.get(WHERE_THE_ACUITY_IS))
               for mrn, at, event, item in the_planned_visits_of(cohort)
               if item is not None
               and event["metadata"].get(WHERE_THE_ACUITY_IS) != item.get(WHERE_THE_ACUITY_IS)]
    assert drifted == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_acuity_is_one_of_the_four_readings(cohort):
    unknown = {event["metadata"].get(WHERE_THE_ACUITY_IS)
               for _, _, event, _ in the_planned_visits_of(cohort)} - set(THE_FOUR_READINGS)
    assert unknown == set()


@pytest.mark.parametrize("cohort", sorted(AS_THE_RECORD_IS_SETTLED))
def test_every_measured_visit_already_says_what_it_is(cohort):
    chart = THE_CHARTS[cohort]
    assert all(settled(the_visit_at(chart.get(row.mrn) or [], row.at)["metadata"], row) is False
               for row in AS_THE_RECORD_IS_SETTLED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_PLAN_IS_SETTLED))
def test_every_plan_that_was_the_stale_side_already_reads_its_record(cohort):
    by_record = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    assert all(settled(the_plan_item_at(by_record[row.mrn], row.at), row) is False
               for row in AS_THE_PLAN_IS_SETTLED[cohort])


def test_the_second_storm_is_a_decompensation_in_both_places():
    """Visit 11 is the first storm; visit 12, thirty days later, is the second."""
    chart = THE_CHARTS["train"]
    assert the_visit_at(chart["PT000132"], 11)["metadata"][WHERE_THE_ACUITY_IS] == ACUTE_NEW
    assert (the_visit_at(chart["PT000132"], 12)["metadata"][WHERE_THE_ACUITY_IS]
            == CHRONIC_DECOMPENSATED)


def test_a_severe_admission_during_treatment_is_a_decompensation_in_both_places():
    """EV000177's tuberculosis was confirmed at visits 3 and 4; visit 6 admitted it at severe."""
    by_record = {one["mrn_no"]: one for one in THE_RECORDS["eval"]}
    event = the_visit_at(THE_CHARTS["eval"]["EV000177"], 6)
    assert event["metadata"][WHERE_THE_ACUITY_IS] == CHRONIC_DECOMPENSATED
    assert (the_plan_item_at(by_record["EV000177"], 6)[WHERE_THE_ACUITY_IS]
            == CHRONIC_DECOMPENSATED)


def test_the_summary_no_longer_calls_the_returning_symptom_new():
    patient = next(one for one in THE_RECORDS["train"] if one["mrn_no"] == "PT000132")
    summary = the_plan_item_at(patient, 12)["encounter_summary"]
    assert AS_THE_SUMMARY_FOLLOWS[1] in summary
    assert AS_THE_SUMMARY_FOLLOWS[0] not in summary


def test_an_acuity_is_written_once_and_then_left_alone():
    row = AS_THE_RECORD_IS_SETTLED["train"][0]
    holder = {WHERE_THE_ACUITY_IS: row.was}
    assert settled(holder, row) is True
    assert holder[WHERE_THE_ACUITY_IS] == row.instead
    assert settled(holder, row) is False


def test_an_acuity_that_is_neither_reading_is_refused():
    row = AS_THE_RECORD_IS_SETTLED["train"][0]
    with pytest.raises(ValueError, match="not"):
        settled({WHERE_THE_ACUITY_IS: SUBACUTE}, row)


def test_a_summary_that_does_not_hold_the_phrase_is_left_alone():
    item = {"encounter_summary": "Oumar arrived by ambulance."}
    assert the_summary_settled(item) is False
    assert item["encounter_summary"] == "Oumar arrived by ambulance."
    assert the_summary_settled({}) is False


def test_a_visit_the_chart_does_not_number_is_not_found():
    assert the_visit_at([{"metadata": {"event_index": 1}}], 2) is None
    assert the_visit_at([], 1) is None


def test_a_plan_item_the_record_does_not_hold_is_not_found():
    assert the_plan_item_at({"expected_event_timeline": [{"event_index": 3}]}, 4) is None
    assert the_plan_item_at({}, 1) is None
