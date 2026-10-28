"""No child's blood count reports a haemoglobin only an adult returns.

Covers `let_a_childs_blood_count_be_a_childs`, and carries the audit itself: in neither cohort
does a patient under twelve carry a haemoglobin above the top of the range published for their age
at that visit, and every count this pass redrew still reads as one sample.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.lab_values import outside_range, reading
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.draw_the_blood_count_from_its_parts import the_lines_of
from sampling.let_a_childs_blood_count_be_a_childs import (
    AS_THE_BAND_IS_A_CHILDS, AS_THE_COUNT_IS_REDRAWN, AS_THE_NOTE_IS_RESTATED, COHORT_FILES,
    the_band_brought_to_the_child, the_count_redrawn, the_entry_at, the_prose_restated,
    the_visit_at)

THE_RECORDS = {cohort: json.loads((DATA_DIR / seeds).read_text(encoding="utf-8"))
               for cohort, (seeds, _) in COHORT_FILES.items()}
THE_CHARTS = {cohort: json.loads((DATA_DIR / chart).read_text(encoding="utf-8"))
              for cohort, (_, chart) in COHORT_FILES.items()}
DAYS_PER_YEAR = 365.25
A_HAEMOGLOBIN = ("hemoglobin", "haemoglobin", "hb")
# The top of the haemoglobin range published for each age, in g/dL, by the age it runs up to.
THE_TOP_OF_A_CHILDS_RANGE = ((0.038, 21.5), (0.077, 18.0), (0.167, 14.0), (0.5, 13.5),
                             (2.0, 13.5), (6.0, 14.0), (12.0, 15.5))
# A reading this far above the published top is a figure no child of that age returns. Published
# intervals differ from each other by a tenth or two, so the margin is what they disagree by.
A_MARGIN_THE_INTERVALS_DISAGREE_BY = 0.5
A_COUNT_WORTH_TRUSTING = {"train": 400, "eval": 80}


def the_top_for(age):
    """The top of the haemoglobin range published for one age, or `None` past childhood."""
    return next((top for upto, top in THE_TOP_OF_A_CHILDS_RANGE if age < upto), None)


def the_childrens_haemoglobins_of(cohort):
    """Every haemoglobin drawn from a patient under twelve, with the age at that visit."""
    chart = THE_CHARTS[cohort]
    for patient in THE_RECORDS[cohort]:
        for event in chart.get(patient["mrn_no"]) or []:
            days_ago = parse_date_offset_days_ago(
                (event.get("metadata") or {}).get("date_offset") or "") or 0.0
            age = max(0.0, float(patient.get("age") or 0.0) - days_ago / DAYS_PER_YEAR)
            top = the_top_for(age)
            if top is None:
                continue
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    if str(metric.get("name") or "").strip().lower() in A_HAEMOGLOBIN:
                        yield patient["mrn_no"], event, age, top, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_counts_rather_than_finding_none(cohort):
    assert len(list(the_childrens_haemoglobins_of(cohort))) >= A_COUNT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_child_is_told_an_adults_haemoglobin_is_normal(cohort):
    """A raised haemoglobin a record flags is a finding; one it calls normal is an adult's."""
    an_adults = [(mrn, (event.get("metadata") or {}).get("event_index"), round(age, 2),
                  metric.get("observed_value"), top)
                 for mrn, event, age, top, metric in the_childrens_haemoglobins_of(cohort)
                 if not metric.get("is_abnormal")
                 and "g/dl" in str(metric.get("observed_value") or "").lower()
                 and (reading(metric.get("observed_value")) or 0.0)
                 > top + A_MARGIN_THE_INTERVALS_DISAGREE_BY]
    assert an_adults == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_COUNT_IS_REDRAWN))
def test_every_redrawn_count_still_reads_as_one_sample(cohort):
    chart = THE_CHARTS[cohort]
    adrift = []
    for row in AS_THE_COUNT_IS_REDRAWN[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        for position, figure in row.series:
            lines = the_lines_of((event.get("lab_results") or [])[position].get("metrics") or [])
            if not {"haemoglobin", "haematocrit", "concentration"} <= set(lines):
                continue
            implied = lines["haemoglobin"].figure * 100.0 / lines["concentration"].figure
            if abs(implied - lines["haematocrit"].figure) > 0.1:
                adrift.append((row.mrn, row.at, position, implied, lines["haematocrit"].figure))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_COUNT_IS_REDRAWN))
def test_no_redrawn_line_is_left_flagged_against_its_own_range(cohort):
    chart = THE_CHARTS[cohort]
    denied = []
    for row in AS_THE_COUNT_IS_REDRAWN[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        for position, figure in row.series:
            for metric in (event.get("lab_results") or [])[position].get("metrics") or []:
                abnormal = outside_range(metric.get("observed_value"),
                                         metric.get("reference_range"))
                if abnormal is not None and abnormal != bool(metric.get("is_abnormal")):
                    denied.append((row.mrn, row.at, position, metric.get("name")))
    assert denied == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_COUNT_IS_REDRAWN))
def test_every_measured_count_still_names_its_record(cohort):
    chart = THE_CHARTS[cohort]
    missing = [row for row in AS_THE_COUNT_IS_REDRAWN[cohort]
               if the_visit_at(chart.get(row.mrn) or [], row.at) is None]
    assert missing == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_COUNT_IS_REDRAWN))
def test_no_stay_is_redrawn_twice(cohort):
    named = [(row.mrn, row.at) for row in AS_THE_COUNT_IS_REDRAWN[cohort]]
    assert len(set(named)) == len(named)


@pytest.mark.parametrize("cohort", sorted(AS_THE_BAND_IS_A_CHILDS))
def test_every_band_brought_to_a_child_reads_the_childs_range(cohort):
    chart = THE_CHARTS[cohort]
    assert all(the_band_brought_to_the_child(
        the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
        for row in AS_THE_BAND_IS_A_CHILDS[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_NOTE_IS_RESTATED))
def test_no_note_still_quotes_a_haemoglobin_that_moved(cohort):
    chart, records = THE_CHARTS[cohort], THE_RECORDS[cohort]
    by_record = {patient["mrn_no"]: patient for patient in records}
    still = []
    for row in AS_THE_NOTE_IS_RESTATED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        entry = the_entry_at(by_record[row.mrn].get("expected_event_timeline") or [], row.at)
        written = json.dumps([(event.get("note") or {}).get("note") or {}, entry or {}],
                             ensure_ascii=False)
        if row.was in written:
            still.append((row.mrn, row.at, row.was))
        if row.instead not in written:
            still.append((row.mrn, row.at, row.instead))
    assert still == []


def test_a_draw_the_record_already_placed_in_range_is_left_alone():
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": [
        {"name": "Hemoglobin", "observed_value": "11.5 g/dL"}]}]}
    assert the_count_redrawn(event, "PT000000", 1, ((0, None),)) == 0
    assert event["lab_results"][0]["metrics"][0]["observed_value"] == "11.5 g/dL"


def test_a_figure_already_written_is_not_redrawn_again():
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": [
        {"name": "Hemoglobin", "observed_value": "12.0 g/dL", "reference_range": "11.5-16.5 g/dL"},
        {"name": "Haematocrit", "observed_value": "35.0 %", "reference_range": "33-39 %"},
        {"name": "Mean Cell Haemoglobin Concentration", "observed_value": "34.3 g/dL",
         "reference_range": "32-36 g/dL"}]}]}
    assert the_count_redrawn(event, "PT000000", 1, ((0, 12.0),)) == 0


def test_a_haemoglobin_that_would_fall_outside_its_own_range_is_refused():
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": [
        {"name": "Hemoglobin", "observed_value": "16.0 g/dL", "reference_range": "11.5-16.5 g/dL"},
        {"name": "Haematocrit", "observed_value": "47.0 %", "reference_range": "33-39 %"},
        {"name": "Mean Cell Haemoglobin Concentration", "observed_value": "34.0 g/dL",
         "reference_range": "32-36 g/dL"}]}]}
    with pytest.raises(ValueError, match="falls outside"):
        the_count_redrawn(event, "PT000000", 1, ((0, 11.0),))


def test_a_panel_the_visit_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="No panel 3"):
        the_count_redrawn({"lab_results": []}, "PT000000", 1, ((3, 12.0),))


def test_a_panel_with_no_haemoglobin_is_refused():
    event = {"lab_results": [{"panel_name": "Urinalysis", "metrics": [
        {"name": "Protein", "observed_value": "Negative"}]}]}
    with pytest.raises(ValueError, match="No haemoglobin"):
        the_count_redrawn(event, "PT000000", 1, ((0, 12.0),))


def test_a_band_that_reads_neither_range_is_refused():
    row = AS_THE_BAND_IS_A_CHILDS["train"][0]
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": [
        {"name": row.measures, "observed_value": "34.6 %", "reference_range": "40-50 %"}]}]}
    with pytest.raises(ValueError, match="judges its"):
        the_band_brought_to_the_child(event, row)


def test_a_quotation_the_visit_does_not_make_restates_nothing():
    row = AS_THE_NOTE_IS_RESTATED["train"][0]
    event = {"note": {"note": {"subjective": "No blood count was drawn."}}}
    assert the_prose_restated(event, None, row) == 0


def test_the_red_cells_follow_the_haemoglobin_that_moved():
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": [
        {"name": "Hemoglobin", "observed_value": "16.0 g/dL", "reference_range": "11.5-16.5 g/dL"},
        {"name": "Haematocrit", "observed_value": "47.0 %", "reference_range": "30-50 %"},
        {"name": "Red Blood Cell Count", "observed_value": "5.3 x10^12/L",
         "reference_range": "3.0-6.0 x10^12/L"},
        {"name": "Mean Cell Volume", "observed_value": "88 fL", "reference_range": "70-100 fL"},
        {"name": "Mean Cell Haemoglobin Concentration", "observed_value": "34.0 g/dL",
         "reference_range": "32-36 g/dL"}]}]}
    assert the_count_redrawn(event, "PT000000", 1, ((0, 12.0),)) == 1
    lines = the_lines_of(event["lab_results"][0]["metrics"])
    assert lines["haemoglobin"].metric["observed_value"] == "12.0 g/dL"
    assert lines["haematocrit"].figure == pytest.approx(
        12.0 * 100.0 / lines["concentration"].figure, abs=0.1)
    assert lines["red cells"].figure == pytest.approx(
        lines["haematocrit"].figure * 10.0 / lines["volume"].figure, abs=0.1)


def test_a_timeline_entry_is_found_by_the_index_it_numbers_itself_with():
    timeline = [{"event_index": 1}, {"event_index": 13}]
    assert the_entry_at(timeline, 13) is timeline[1]
    assert the_entry_at(timeline, 2) is None
