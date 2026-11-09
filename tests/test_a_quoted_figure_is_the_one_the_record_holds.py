"""A quoted figure is the one the record holds.

Seventeen passages, three recorded weights, one infusion rate and three stored results disagreed
with the panel, the chart row or the neighbouring visits that settle them.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_quoted_figure_be_the_one_the_record_holds import (
    AS_THE_BODY_IS_WEIGHED,
    AS_THE_FIGURE_READS,
    AS_THE_RATE_IS_RUN,
    AS_THE_RESULT_IS_STORED,
    PASSAGES_THE_RECORD_CONTRADICTS,
    RECORDS_THEY_SIT_IN,
    the_body_settled,
    the_figure_settled,
    the_reading_is_settled,
    the_readings_of,
    the_rate_settled,
    the_result_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
A_FIGURE = re.compile(r"(\d+(?:\.\d+)?)")


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _readings(row, metric):
    return [one["observed_value"] for panel in _the_visit(row).get("lab_results") or ()
            for one in panel.get("metrics") or () if one["name"] == metric]


def test_every_moved_passage_quotes_the_figure_its_record_holds():
    for row in AS_THE_FIGURE_READS:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at, row.field)
        assert row.was not in written, (row.mrn, row.at, row.field)


def test_no_replacement_contains_the_passage_it_replaced():
    """A replacement holding its own anchor would move again on every run."""
    for row in AS_THE_FIGURE_READS:
        assert row.was not in row.instead, (row.mrn, row.at, row.field)


def test_the_hyperosmolar_glucose_is_the_one_its_panel_measured():
    row = next(one for one in AS_THE_FIGURE_READS if one.at == 10 and "glucose" in one.was.lower())
    written = ((_the_visit(row).get("note") or {}).get("note") or {})["objective"]
    quoted = float(A_FIGURE.search(row.instead).group(1))
    assert quoted in {float(A_FIGURE.search(str(one)).group(1))
                      for one in _readings(row, "Glucose")}
    assert "810" in written


def test_one_creatinine_no_longer_carries_two_filtration_rates():
    row = next(one for one in AS_THE_RESULT_IS_STORED if one.metric == "Serum Creatinine")
    readings = _readings(row, "Serum Creatinine")
    assert len(readings) == len(set(readings)), readings


def test_a_creatinine_called_normal_sits_inside_its_own_range():
    row = next(one for one in AS_THE_RESULT_IS_STORED if one.metric == "Creatinine")
    stored = [one for panel in _the_visit(row).get("lab_results") or ()
              for one in panel.get("metrics") or () if one["name"] == "Creatinine"]
    assert stored
    for one in stored:
        low, high = (float(figure) for figure in A_FIGURE.findall(one["reference_range"])[:2])
        assert low <= float(A_FIGURE.search(one["observed_value"]).group(1)) <= high
        assert one["is_abnormal"] is False


def test_one_dipstick_result_is_flagged_one_way():
    row = next(one for one in AS_THE_RESULT_IS_STORED if one.metric == "Urine Glucose")
    flags = {one["is_abnormal"] for panel in _the_visit(row).get("lab_results") or ()
             for one in panel.get("metrics") or ()
             if str(one["observed_value"]) == row.was}
    assert flags == {True}


def test_every_moved_weight_is_the_one_its_neighbours_hold():
    for row in AS_THE_BODY_IS_WEIGHED:
        assert (_the_visit(row).get("vitals") or {})["weight_kg"] == row.instead, row.mrn


def test_the_infusion_rate_follows_the_weight_its_plan_computes_from():
    row = AS_THE_RATE_IS_RUN[0]
    weight = (_the_visit(row).get("vitals") or {})["weight_kg"]
    ordered = next(one["dosage"] for one in _the_visit(row).get("medications") or ()
                   if one["drug_name"] == row.drug)
    assert ordered == round(weight * 0.1, 1)


def test_a_settled_record_moves_nothing():
    for row in AS_THE_FIGURE_READS:
        assert the_figure_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)
    for row in AS_THE_BODY_IS_WEIGHED:
        assert the_body_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in AS_THE_RATE_IS_RUN:
        assert the_rate_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in AS_THE_RESULT_IS_STORED:
        assert the_result_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn


def test_a_field_holding_neither_reading_is_refused():
    row = AS_THE_FIGURE_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: "Reviewed and stable."}}}]
    with pytest.raises(ValueError, match="does not say"):
        the_figure_settled(encounters, row)


def test_a_weight_that_is_neither_reading_is_refused():
    row = AS_THE_BODY_IS_WEIGHED[0]
    encounters = [{"metadata": {"event_index": row.at}, "vitals": {"weight_kg": 60.0}}]
    with pytest.raises(ValueError, match="weighs"):
        the_body_settled(encounters, row)


def test_a_visit_without_the_order_is_refused():
    row = AS_THE_RATE_IS_RUN[0]
    encounters = [{"metadata": {"event_index": row.at}, "medications": []}]
    with pytest.raises(ValueError, match="has no"):
        the_rate_settled(encounters, row)


def test_the_census_counts_the_passages_and_the_records():
    assert len(AS_THE_FIGURE_READS) == PASSAGES_THE_RECORD_CONTRADICTS
    moved = {row.mrn for row in AS_THE_FIGURE_READS + AS_THE_BODY_IS_WEIGHED}
    moved |= {row.mrn for row in AS_THE_RATE_IS_RUN} | {row.mrn for row in AS_THE_RESULT_IS_STORED}
    assert len(moved) == RECORDS_THEY_SIT_IN


def test_the_readings_of_a_metric_come_back_in_panel_order():
    row = next(one for one in AS_THE_RESULT_IS_STORED if one.metric == "Serum Creatinine")
    readings = the_readings_of(_the_visit(row), row.metric)
    assert [one["observed_value"] for one in readings] == _readings(row, row.metric)
    assert the_readings_of(_the_visit(row), "Nothing Measured") == []


def test_a_flag_only_row_is_settled_once_every_reading_carries_the_flag():
    row = next(one for one in AS_THE_RESULT_IS_STORED if one.instead is None)
    assert the_reading_is_settled([{"is_abnormal": row.abnormal}], row)
    assert not the_reading_is_settled([{"is_abnormal": not row.abnormal}], row)


def test_a_figure_row_is_settled_once_any_reading_holds_the_figure():
    row = next(one for one in AS_THE_RESULT_IS_STORED if one.instead is not None)
    assert the_reading_is_settled([{"observed_value": row.instead}], row)
    assert not the_reading_is_settled([{"observed_value": row.was}], row)


def test_one_leaked_number_is_gone_from_all_three_of_its_slots():
    """3632 was a saline bolus, a C-reactive protein and a pulse in one narrative."""
    visit = _the_visit(next(one for one in AS_THE_FIGURE_READS if one.mrn == "PT000326"))
    narrative = visit["note"]["note"]["hospital_course_narrative"]
    assert "3632" not in narrative
    assert "a 120 mL 0.9% saline bolus" in narrative
    assert "CRP (346 mg/L)" in narrative


def test_each_replacement_is_the_figure_the_record_itself_holds():
    visit = _the_visit(next(one for one in AS_THE_FIGURE_READS if one.mrn == "PT000326"))
    narrative = visit["note"]["note"]["hospital_course_narrative"]
    bolus = next(one for one in visit["medications"]
                 if one["drug_name"] == "sodium chloride 0.9%")
    assert bolus["dosage"] == 120.0
    panel = next(one for one in visit["lab_results"]
                 if one["panel_name"].endswith("Reactive Protein") and one["day"] == 1)
    assert panel["metrics"][0]["observed_value"] == "346 mg/L"
    evening = [row for row in visit["observation_chart"]
               if row["day"] == 1 and row["clock_time"] in ("18:00", "22:00")]
    assert [row["vitals"]["PR"] for row in evening] == [136, 134]
    assert [row["vitals"]["RR"] for row in evening] == [39, 36]
    assert "PR 136 \u2192 134" in narrative and "RR 39 \u2192 36" in narrative


def test_every_vitals_sentence_of_that_narrative_reads_as_its_chart_does():
    """The same note gave a four-month-old a pulse of ninety; the chart never did."""
    visit = _the_visit(next(one for one in AS_THE_FIGURE_READS if one.mrn == "PT000326"))
    narrative = visit["note"]["note"]["hospital_course_narrative"].replace("\u202f", " ")
    charted = {(row["day"], row["clock_time"]): row["vitals"]
               for row in visit["observation_chart"]}
    for day, clock in ((1, "12:00"), (2, "06:00"), (4, "06:00")):
        vitals = charted[(day, clock)]
        assert f"PR {vitals['PR']}" in narrative, (day, clock)
        assert f"RR {vitals['RR']}" in narrative, (day, clock)
    # And none of the adult figures it used to carry survives.
    for adult in ("PR 130", "PR 110", "PR 90,", "RR 38,", "RR 28,", "RR 19,"):
        assert adult not in narrative, adult


def test_that_narrative_never_slows_an_infant_below_its_own_chart():
    """Every pulse the note states sits inside the range the chart recorded."""
    visit = _the_visit(next(one for one in AS_THE_FIGURE_READS if one.mrn == "PT000326"))
    narrative = visit["note"]["note"]["hospital_course_narrative"].replace("\u202f", " ")
    charted = [row["vitals"]["PR"] for row in visit["observation_chart"]]
    stated = [int(one) for one in re.findall(r"PR (\d+)", narrative)]
    assert stated
    assert min(stated) >= min(charted) and max(stated) <= max(charted)
