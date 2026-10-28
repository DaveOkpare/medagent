"""No header summarises a panel of a grade no summary holds.

Covers `let_a_normal_header_answer_to_the_panel_beneath_it`, and carries the audit itself: in
neither cohort does a timeline header call a panel normal while that visit's own draw of it holds
a haemoglobin that is transfused, a creatinine or urea of renal failure, a filtration rate of
stage four kidney disease or a bicarbonate of metabolic acidosis.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_normal_header_answer_to_the_panel_beneath_it import (
    AS_THE_HEADER_ANSWERS, AS_THE_PANEL_IS_SUMMARISED, COHORT_FILES,
    THE_GRADES_A_SUMMARY_CANNOT_HOLD, answered, the_entry_at, the_grade_denied,
    the_grade_reached, the_header_restated, the_reading_a_summary_denies, the_visit_at)

THE_RECORDS = {cohort: json.loads((DATA_DIR / seeds).read_text(encoding="utf-8"))
               for cohort, (seeds, _) in COHORT_FILES.items()}
THE_CHARTS = {cohort: json.loads((DATA_DIR / chart).read_text(encoding="utf-8"))
              for cohort, (_, chart) in COHORT_FILES.items()}
# A floor under the audit, so that a run reading no headers cannot report no faults.
A_HEADER_WORTH_TRUSTING = {"train": 2000, "eval": 600}


def the_headers_of(cohort):
    """Every panel a record's timeline summarises as normal, with the visit that answers it."""
    chart = THE_CHARTS[cohort]
    for patient in THE_RECORDS[cohort]:
        for entry in patient.get("expected_event_timeline") or []:
            event = the_visit_at(chart.get(patient["mrn_no"]) or [], entry.get("event_index"))
            if event is None:
                continue
            for line in (entry.get("key_highlights") or {}).get("lab_highlights") or []:
                panel, _, summary = line.partition(": ")
                if summary.strip().lower() == AS_THE_PANEL_IS_SUMMARISED:
                    yield patient["mrn_no"], entry.get("event_index"), panel, event


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_audit_reads_the_headers_rather_than_finding_none(cohort):
    assert len(list(the_headers_of(cohort))) >= A_HEADER_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_header_summarises_a_panel_of_a_grade_no_summary_holds(cohort):
    denied = [(mrn, at, panel, the_reading_a_summary_denies(event, panel))
              for mrn, at, panel, event in the_headers_of(cohort)
              if the_reading_a_summary_denies(event, panel) is not None]
    assert denied == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_HEADER_ANSWERS))
def test_every_measured_header_still_names_its_record(cohort):
    chart = THE_CHARTS[cohort]
    by_record = {patient["mrn_no"]: patient for patient in THE_RECORDS[cohort]}
    missing = [row for row in AS_THE_HEADER_ANSWERS[cohort]
               if row.mrn not in by_record
               or the_visit_at(chart.get(row.mrn) or [], row.at) is None
               or the_entry_at(by_record[row.mrn].get("expected_event_timeline") or [],
                              row.at) is None]
    assert missing == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_HEADER_ANSWERS))
def test_no_measured_header_is_named_twice(cohort):
    rows = AS_THE_HEADER_ANSWERS[cohort]
    assert len(set(rows)) == len(rows)


def test_a_haemoglobin_that_is_transfused_is_a_grade_no_summary_holds():
    assert the_grade_denied({"name": "Hemoglobin", "observed_value": "5.9 g/dL"}).under == 8.0
    assert the_grade_denied({"name": "Hemoglobin", "observed_value": "8.0 g/dL"}) is None


def test_a_grade_is_read_in_the_unit_it_is_written_for():
    in_micromoles = {"name": "Creatinine", "observed_value": "345 umol/L"}
    in_milligrams = {"name": "Creatinine", "observed_value": "1.1 mg/dL"}
    assert the_grade_denied(in_micromoles) is not None
    assert the_grade_denied(in_milligrams) is None


def test_a_creatinine_in_milligrams_reaches_the_same_grade():
    assert the_grade_denied({"name": "Creatinine", "observed_value": "3.9 mg/dL"}) is not None


def test_a_reading_with_no_figure_reaches_no_grade():
    assert the_grade_denied({"name": "Creatinine", "observed_value": "Haemolysed"}) is None


def test_a_glycated_haemoglobin_is_not_a_haemoglobin():
    assert the_grade_denied({"name": "Hemoglobin A1c", "observed_value": "4.1 %"}) is None


def test_a_grade_is_reached_as_a_multiple_of_its_own_limit():
    creatinine = {"name": "Creatinine", "observed_value": "1277 umol/L"}
    bicarbonate = {"name": "Bicarbonate", "observed_value": "6 mmol/L"}
    reached = the_grade_reached(creatinine, the_grade_denied(creatinine))
    assert reached == pytest.approx(1277 / 200)
    assert the_grade_reached(bicarbonate, the_grade_denied(bicarbonate)) == pytest.approx(15 / 6)


def test_the_draw_furthest_past_its_grade_is_the_one_stated():
    event = {"lab_results": [
        {"panel_name": "Electrolytes and Renal Function",
         "metrics": [{"name": "Creatinine", "observed_value": "210 umol/L"},
                     {"name": "Bicarbonate", "observed_value": "6 mmol/L"}]}]}
    stated = the_reading_a_summary_denies(event, "Electrolytes and Renal Function")
    assert stated["name"] == "Bicarbonate"


def test_a_panel_the_visit_does_not_hold_answers_nothing():
    event = {"lab_results": [{"panel_name": "Full Blood Count", "metrics": []}]}
    assert the_reading_a_summary_denies(event, "Electrolytes and Renal Function") is None


def test_a_header_states_the_metric_and_the_value_the_panel_recorded():
    metric = {"name": "Estimated Glomerular Filtration Rate",
              "observed_value": "12 mL/min/1.73m2"}
    assert the_header_restated("Electrolytes and Renal Function", metric) == (
        "Electrolytes and Renal Function: Estimated Glomerular Filtration Rate 12 mL/min/1.73m2")


def test_a_header_summarising_an_ordinary_panel_is_left_alone():
    entry = {"key_highlights": {"lab_highlights": ["Full Blood Count: within normal limits"]}}
    event = {"lab_results": [{"panel_name": "Full Blood Count",
                              "metrics": [{"name": "Hemoglobin", "observed_value": "11.9 g/dL"}]}]}
    assert answered(entry, event, "Full Blood Count") is None
    assert entry["key_highlights"]["lab_highlights"] == ["Full Blood Count: within normal limits"]


def test_a_header_already_answered_is_left_alone():
    entry = {"key_highlights": {"lab_highlights": ["Full Blood Count: Hemoglobin 5.9 g/dL"]}}
    event = {"lab_results": [{"panel_name": "Full Blood Count",
                              "metrics": [{"name": "Hemoglobin", "observed_value": "5.9 g/dL"}]}]}
    assert answered(entry, event, "Full Blood Count") is None


def test_a_header_keeps_the_other_panels_it_summarises():
    entry = {"key_highlights": {"lab_highlights": [
        "Malaria Rapid Diagnostic Test: Negative",
        "Full Blood Count: within normal limits"]}}
    event = {"lab_results": [{"panel_name": "Full Blood Count",
                              "metrics": [{"name": "Hemoglobin", "observed_value": "5.9 g/dL"}]}]}
    assert answered(entry, event, "Full Blood Count") == "a haemoglobin that is transfused"
    assert entry["key_highlights"]["lab_highlights"] == [
        "Malaria Rapid Diagnostic Test: Negative", "Full Blood Count: Hemoglobin 5.9 g/dL"]


def test_an_entry_with_no_highlights_at_all_answers_nothing():
    assert answered({"key_highlights": {"lab_highlights": []}}, {}, "Full Blood Count") is None
    assert answered({}, {}, "Full Blood Count") is None


def test_a_timeline_entry_is_found_by_the_index_it_numbers_itself_with():
    timeline = [{"event_index": 1}, {"event_index": 12}]
    assert the_entry_at(timeline, 12) is timeline[1]
    assert the_entry_at(timeline, 2) is None


def test_every_grade_names_a_bound_to_be_judged_against():
    assert all(grade.under is not None or grade.over is not None
               for grade in THE_GRADES_A_SUMMARY_CANNOT_HOLD)
