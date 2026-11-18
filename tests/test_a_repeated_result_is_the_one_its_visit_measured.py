"""A result a record repeats is the one its own visit measured.

Covers `let_a_repeated_result_be_the_one_its_visit_measured`: every figure and reading it moves,
the notes and highlights that follow them, the census of what the audit reported, and the one
repeat that is a settled sliding scale rather than a copy.
"""

import functools
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_repeated_result_be_the_one_its_visit_measured import (
    AS_THE_HIGHLIGHT_READS,
    AS_THE_PASSAGE_READS,
    AS_THE_RESULT_READS,
    AS_THE_VITALS_READ,
    OF_THOSE_A_FIGURE_COPIED_ACROSS_VISITS,
    OF_THOSE_A_SETTLED_SLIDING_SCALE,
    OF_THOSE_READINGS_THREE_REVIEWS_SHARED,
    PANELS_THE_AUDIT_REPORTED,
    VITALS_REPEATS_THE_AUDIT_REPORTED,
    the_passage_written,
    the_result_written,
    the_vitals_written,
)

CHARTED_VITALS = ("BP", "PR", "Temp_celsius", "RR", "oxygen_saturation_pct")
A_SLIDING_SCALE = "PT000031"


@functools.lru_cache(maxsize=2)
def the_charts(cohort: str):
    """One cohort's records, keyed by record number."""
    return read(ROOT / "src" / "data" / ("emr.json" if cohort == "train" else "emr_eval.json"))


@functools.lru_cache(maxsize=2)
def the_profiles(cohort: str):
    """One cohort's patients, keyed by record number."""
    name = "patients.json" if cohort == "train" else "patient_eval.json"
    return {str(one.get("mrn_no")): one for one in read(ROOT / "src" / "data" / name)}


def the_visit(row):
    """The visit a row addresses."""
    return next(one for one in the_charts(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def the_metric(row):
    """The one metric a result row addresses."""
    return next(metric for panel in the_visit(row).get("lab_results") or []
                if panel.get("panel_name") == row.panel
                for metric in panel["metrics"] if metric["name"] == row.metric)


A_RESULT = pytest.mark.parametrize("row", AS_THE_RESULT_READS,
                                   ids=[f"{row.mrn}-{row.at}-{row.metric}"
                                        for row in AS_THE_RESULT_READS])
A_READING = pytest.mark.parametrize("row", AS_THE_VITALS_READ,
                                    ids=[f"{row.mrn}-{row.at}-{row.field}"
                                         for row in AS_THE_VITALS_READ])
A_PASSAGE = pytest.mark.parametrize("row", AS_THE_PASSAGE_READS,
                                    ids=[f"{row.mrn}-{row.at}-{row.field}"
                                         for row in AS_THE_PASSAGE_READS])


# ==========================================================================
# EVERY FIGURE THE PASS MOVES
# ==========================================================================

@A_RESULT
def test_each_result_reads_the_figure_its_visit_measured(row):
    assert the_metric(row)["observed_value"] == row.instead


@A_RESULT
def test_no_result_still_reads_the_figure_it_repeated(row):
    assert the_metric(row)["observed_value"] != row.was


@A_RESULT
def test_each_flag_is_the_one_its_own_range_gives(row):
    """A ferritin brought up into range is no longer abnormal; an MCV below it still is."""
    if row.abnormal is None:
        return
    assert the_metric(row)["is_abnormal"] is row.abnormal


@A_RESULT
def test_a_settled_result_is_not_written_twice(row):
    assert the_result_written(row, the_visit(row)) is False


@A_READING
def test_each_reading_is_the_one_its_visit_took(row):
    assert (the_visit(row).get("vitals") or {})[row.field] == row.instead


@A_READING
def test_a_settled_reading_is_not_written_twice(row):
    assert the_vitals_written(row, the_visit(row)) is False


@A_PASSAGE
def test_each_note_restates_the_figure_its_record_now_holds(row):
    body = (the_visit(row).get("note") or {}).get("note") or {}
    assert row.instead in body[row.field]
    assert row.was not in body[row.field]


@A_PASSAGE
def test_a_settled_passage_is_not_written_twice(row):
    assert the_passage_written(row, the_visit(row)) is False


@pytest.mark.parametrize("row", AS_THE_HIGHLIGHT_READS,
                         ids=[f"{row.mrn}-{row.at}" for row in AS_THE_HIGHLIGHT_READS])
def test_each_highlight_follows_the_panel_it_quotes(row):
    entry = next(one for one in the_profiles(row.cohort)[row.mrn]["expected_event_timeline"]
                 if one.get("event_index") == row.at)
    highlights = entry["key_highlights"]["lab_highlights"]
    assert row.instead in highlights
    assert row.was not in highlights


# ==========================================================================
# WHAT THE GUARDS REFUSE
# ==========================================================================

def test_a_result_holding_neither_figure_is_refused():
    row = AS_THE_RESULT_READS[0]
    event = {"lab_results": [{"panel_name": row.panel,
                              "metrics": [{"name": row.metric, "observed_value": "1 mg/mmol"}]}]}
    with pytest.raises(ValueError, match="not the"):
        the_result_written(row, event)


def test_a_visit_without_the_metric_is_refused():
    row = AS_THE_RESULT_READS[0]
    with pytest.raises(ValueError, match="metrics, not one"):
        the_result_written(row, {"lab_results": []})


def test_a_reading_holding_neither_figure_is_refused():
    row = AS_THE_VITALS_READ[0]
    with pytest.raises(ValueError, match="reads"):
        the_vitals_written(row, {"vitals": {row.field: "999/999"}})


def test_a_passage_without_its_clause_is_refused():
    row = AS_THE_PASSAGE_READS[0]
    with pytest.raises(ValueError, match="0 times, not once"):
        the_passage_written(row, {"note": {"note": {row.field: "nothing of the sort"}}})


# ==========================================================================
# NO FIGURE IS REPEATED ANY MORE, AND THE ONE THAT IS, IS A SCALE
# ==========================================================================

def the_panels_repeated(mrn: str, encounters) -> int:
    """How many measured panels one record holds three times or more, values and all.

    Measured means what `audit_emr_detail._carries_a_measurement` means by it: a figure rather
    than a positive or a negative, because a rapid test reads the same at every antenatal visit
    and that is a patient without the infection rather than a copied panel.
    """
    seen = {}
    for event in encounters:
        for panel in event.get("lab_results") or ():
            if any(re.search(r"\d", str(metric.get("observed_value") or ""))
                   for metric in panel.get("metrics") or ()):
                frozen = json.dumps(panel, sort_keys=True)
                seen[frozen] = seen.get(frozen, 0) + 1
    return sum(1 for count in seen.values() if count > 2)


def the_snapshots_repeated(encounters) -> int:
    """How many vitals snapshots one record holds more than once."""
    seen = {}
    for event in encounters:
        snapshot = json.dumps(event.get("vitals") or {}, sort_keys=True)
        if snapshot != "{}":
            seen[snapshot] = seen.get(snapshot, 0) + 1
    return sum(1 for count in seen.values() if count > 1)


@pytest.mark.parametrize("cohort", ("train", "eval"))
def test_no_record_repeats_a_panel_but_the_one_sliding_scale(cohort):
    repeated = {mrn for mrn, encounters in the_charts(cohort).items()
                if the_panels_repeated(mrn, encounters)}
    assert repeated <= {A_SLIDING_SCALE}


@pytest.mark.parametrize("cohort", ("train", "eval"))
def test_no_record_repeats_a_vitals_snapshot(cohort):
    repeated = {mrn for mrn, encounters in the_charts(cohort).items()
                if the_snapshots_repeated(encounters)}
    assert repeated == set()


def test_the_one_repeat_left_is_a_settled_sliding_scale():
    """Her capillary glucose falls 620 to 83 on day 1 and then reads 81 three times on day 2."""
    event = next(one for one in the_charts("train")[A_SLIDING_SCALE]
                 if (one.get("metadata") or {}).get("event_index") == 11)
    readings = [metric["observed_value"]
                for panel in event["lab_results"] if panel["panel_name"].startswith("Capillary")
                for metric in panel["metrics"]]
    assert readings[0] == "620 mg/dL"
    assert readings.count("81 mg/dL") == 3
    assert OF_THOSE_A_SETTLED_SLIDING_SCALE == 1


def test_the_census_adds_up():
    assert (OF_THOSE_A_FIGURE_COPIED_ACROSS_VISITS + OF_THOSE_A_SETTLED_SLIDING_SCALE
            == PANELS_THE_AUDIT_REPORTED)
    assert VITALS_REPEATS_THE_AUDIT_REPORTED == 3
    assert OF_THOSE_READINGS_THREE_REVIEWS_SHARED == 1
