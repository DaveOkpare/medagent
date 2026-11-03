"""A walkthrough has the visit it walks through.

Covers `let_a_walkthrough_have_the_visit_it_walks_through`. Every check reads the record rather
than the pass's constants: the chart's own order and indices, the figures the admission eight
months later has to agree with, and the brief's quote read back against the header's timeline.
"""

import functools
import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.integrity_rules import build_patient_context, emr_link_issues
from sampling.let_a_walkthrough_have_the_visit_it_walks_through import (
    THE_RECORD,
    THE_VISIT_SUMMARY,
    THE_WALKTHROUGH,
    the_quote_replaced,
    the_segment_at,
    the_visit_is_on_the_chart,
)
from schema.EMR import EMRTimelineEvent
from schema.patients import PatientBiodata

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_REVIEW_OF_HER_DIABETES = "Type 2 Diabetes Mellitus"
THE_ADMISSION = "Urinary Tract Infection"
# Below this filtration metformin accumulates, which is why the plan names the dose it keeps.
METFORMIN_STOPS_BELOW = 30.0


@functools.lru_cache(maxsize=1)
def the_record():
    """The patient, their chart and their conversations, for the one record this pass touches."""
    patients = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    patient = next(row for row in patients if row["mrn_no"] == THE_RECORD)
    chart = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))[THE_RECORD]
    seeds = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    return patient, chart, seeds


def a_filtration_in(prose):
    """Every estimated filtration rate a passage states, as floats."""
    return [float(found) for found in re.findall(r"(\d+(?:\.\d+)?)\s*mL/min", prose)]


def the_filtrations_reported_by(panels):
    """Every filtration rate one visit's panels observed, ignoring their reference ranges."""
    return [float(re.match(r"(\d+(?:\.\d+)?)", metric["observed_value"]).group(1))
            for panel in panels for metric in panel["metrics"]
            if metric["name"] == "Estimated Glomerular Filtration Rate"]


def test_the_chart_holds_the_review_and_the_admission():
    _patient, chart, _seeds = the_record()
    assert [event["metadata"]["linked_condition"] for event in chart] == [
        A_REVIEW_OF_HER_DIABETES, THE_ADMISSION]


def test_the_review_is_the_first_event_and_the_admission_the_second():
    _patient, chart, _seeds = the_record()
    assert [event["metadata"]["event_index"] for event in chart] == [1, 2]


def test_the_review_happened_before_the_admission():
    _patient, chart, _seeds = the_record()
    assert days_ago(chart[0]["metadata"]["date_offset"]) > days_ago(
        chart[1]["metadata"]["date_offset"])


def test_the_review_is_a_routine_outpatient_follow_up():
    _patient, chart, _seeds = the_record()
    metadata = chart[0]["metadata"]
    assert metadata["setting"] == "Outpatient Clinic"
    assert metadata["severity"] == "Stable"
    assert metadata["acuity"] == "Chronic - Stable / Routine Follow-up"
    assert metadata["is_condition_related"]


def test_every_diagnosis_the_review_records_is_on_her_problem_list():
    patient, chart, _seeds = the_record()
    recorded = {entry["name"] for entry in chart[0]["metadata"]["diagnoses"]}
    assert recorded <= {A_REVIEW_OF_HER_DIABETES, "Essential hypertension"}
    assert {"Type 2 Diabetes Mellitus", "Hypertension"} <= set(patient["medical_conditions"])


def test_the_header_counts_both_visits_and_numbers_them_as_the_chart_does():
    patient, chart, _seeds = the_record()
    assert patient["expected_num_encounters"] == len(chart)
    assert [entry["event_index"] for entry in patient["expected_event_timeline"]] == [
        event["metadata"]["event_index"] for event in chart]


def test_the_planned_timeline_agrees_with_the_chart_on_each_visit():
    patient, chart, _seeds = the_record()
    for entry, event in zip(patient["expected_event_timeline"], chart):
        assert entry["planned_date_offset"] == event["metadata"]["date_offset"]
        assert entry["care_setting"] == event["metadata"]["setting"]
        assert entry["severity"] == event["metadata"]["severity"]
        assert entry["linked_condition"] == event["metadata"]["linked_condition"]


def test_the_walkthrough_cites_the_review():
    _patient, _chart, seeds = the_record()
    segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
    assert segment["linked_emr_event_indices"] == [1]
    assert segment["specific_condition_name"] == A_REVIEW_OF_HER_DIABETES


def test_the_walkthrough_takes_the_severity_of_the_visit_it_explains():
    _patient, chart, seeds = the_record()
    segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
    assert segment["severity"] == chart[0]["metadata"]["severity"]


def test_the_walkthrough_reads_a_visit_the_house_rules_allow_it_to_cite():
    patient, chart, seeds = the_record()
    session = seeds[THE_RECORD]["sessions"][0]
    segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
    context = build_patient_context(patient, chart)
    assert emr_link_issues(segment, context, days_ago(session["date_offset"]) or 0.0) == []


def test_the_brief_quotes_the_summary_of_the_visit_it_cites():
    patient, _chart, seeds = the_record()
    segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
    planned = next(entry for entry in patient["expected_event_timeline"]
                   if entry["event_index"] == segment["linked_emr_event_indices"][0])
    assert f'What actually happened then: "{planned["encounter_summary"]}"' in segment["details"]
    assert planned["encounter_summary"] == THE_VISIT_SUMMARY


def test_the_brief_no_longer_quotes_the_admission():
    patient, _chart, seeds = the_record()
    segment = the_segment_at(seeds, THE_RECORD, THE_WALKTHROUGH)
    admission = next(entry for entry in patient["expected_event_timeline"]
                     if entry["event_index"] == 2)
    assert admission["encounter_summary"] not in segment["details"]


def test_the_recap_names_the_topic_the_session_discusses():
    _patient, _chart, seeds = the_record()
    recaps = json.loads((DATA_DIR / "past_session_summaries.json").read_text(encoding="utf-8"))
    discussed = {segment["specific_condition_name"]
                 for session in seeds[THE_RECORD]["sessions"]
                 for segment in session["segments"]}
    for recap in recaps[THE_RECORD]:
        assert set(recap["topics"]) <= discussed


def test_the_review_leaves_the_admissions_creatinine_room_to_settle_where_it_did():
    _patient, chart, _seeds = the_record()
    at_review = min(the_filtrations_reported_by(chart[0]["lab_results"]))
    through_the_stay = the_filtrations_reported_by(chart[1]["lab_results"])
    assert at_review > max(through_the_stay)


def test_the_metformin_dose_is_one_her_filtration_allows():
    _patient, chart, _seeds = the_record()
    metformin = next(order for order in chart[0]["medications"]
                     if order["drug_name"] == "metformin")
    assert metformin["dosage_unit"] == "mg"
    assert min(the_filtrations_reported_by(chart[0]["lab_results"])) > METFORMIN_STOPS_BELOW


def test_the_review_states_the_filtration_its_own_labs_report():
    _patient, chart, _seeds = the_record()
    stated = a_filtration_in(chart[0]["note"]["note"]["objective"])
    assert stated == the_filtrations_reported_by(chart[0]["lab_results"])


def test_the_review_states_no_age_the_header_could_contradict():
    _patient, chart, _seeds = the_record()
    assert not re.search(r"\d{1,3}\s*year[\s-]*old", json.dumps(chart[0]["note"]))


def test_the_admission_steps_down_to_the_antibiotic_its_own_plan_names():
    _patient, chart, _seeds = the_record()
    narrative = chart[1]["note"]["note"]["hospital_course_narrative"]
    assert "nitrofurantoin" not in narrative
    assert "cefixime" in narrative


def test_the_pass_settles():
    _patient, chart, _seeds = the_record()
    assert the_visit_is_on_the_chart(chart)


def test_a_brief_quoting_something_else_is_left_alone():
    assert the_quote_replaced("Back then: \"an older visit\"", "instead") == (
        "Back then: \"an older visit\"")
    assert the_quote_replaced("no quote here", "instead") == "no quote here"


def test_a_brief_quoting_a_walkthrough_takes_the_new_summary():
    assert the_quote_replaced('What actually happened then: "was" and more.', "instead") == (
        'What actually happened then: "instead" and more.')


@pytest.mark.parametrize("position", [0, 1])
def test_both_visits_validate_against_the_schema(position):
    _patient, chart, _seeds = the_record()
    EMRTimelineEvent.model_validate(chart[position])


def test_the_header_validates_against_the_schema():
    patient, _chart, _seeds = the_record()
    PatientBiodata.model_validate(patient)
