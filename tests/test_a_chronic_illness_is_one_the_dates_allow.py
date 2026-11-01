"""A chronic kidney failure is one the dates in its own record allow.

Eleven visits in six records called a failure chronic days or weeks after a working kidney. The
three the detector still reports are named here with the reason each stays, so a new one shows up
rather than hiding among them.
"""

import json
import pathlib

from sampling.let_a_chronic_illness_be_one_the_dates_allow import (
    AS_THE_LABEL_READS,
    AS_THE_LINK_READS,
    AS_THE_PASSAGE_READS,
    A_CHRONIC_ILLNESS_HAS_LASTED_DAYS,
    the_days_a_normal_kidney_was_last_measured,
    the_failures_the_dates_deny,
    the_kidney_reading_in,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# What the detector still reports, and why it is right to stay. PT000073's own summary records
# three months of tiredness, poor appetite and ankle swelling, so the symptoms carry the
# chronicity its figure does not. PT000295's two visits were here as a figure fault rather than a
# label one -- a creatinine running 405 for a year with a 96 and a 142 in the middle of it -- and
# `let_a_count_be_one_its_neighbours_allow` has since lifted both strays to 405, so the dates no
# longer read against the label.
THE_RESIDUE_LEFT_BY_DESIGN = {("PT000073", 7)}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_every_failure_the_dates_deny_is_one_left_by_design():
    reported = set()
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        reported |= {(mrn, at) for mrn, at, _ in the_failures_the_dates_deny(emr)}
    assert reported == THE_RESIDUE_LEFT_BY_DESIGN


def test_every_moved_label_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_LABEL_READS:
        patients, emr = _cohort(row.cohort)
        held = {str(one["mrn_no"]): one for one in patients}
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        named = {str(one.get("name")) for one in visit["metadata"]["diagnoses"]}
        assert row.was not in named, (row.mrn, row.at)
        assert row.instead in named, (row.mrn, row.at)
        coded = [one["icd10_code"] for one in visit["metadata"]["diagnoses"]
                 if str(one.get("name")) == row.instead]
        assert coded == [row.code]
        entry = next((one for one in held[row.mrn]["expected_event_timeline"]
                      if one["event_index"] == row.at), None)
        assert row.was not in str((entry or {}).get("encounter_summary") or "")
        assert row.was not in " | ".join(
            ((entry or {}).get("key_highlights") or {}).get("diagnosis_highlights") or ())


def test_no_moved_label_leaves_the_chart_and_the_plan_disagreeing():
    """The viewer reads the chart's linked condition against the planned timeline's own copy."""
    for row in AS_THE_LABEL_READS:
        patients, emr = _cohort(row.cohort)
        held = {str(one["mrn_no"]): one for one in patients}
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        entry = next((one for one in held[row.mrn]["expected_event_timeline"]
                      if one["event_index"] == row.at), None)
        if entry is None:
            continue
        assert visit["metadata"].get("linked_condition") == entry.get("linked_condition")
        assert visit["metadata"].get("linked_condition") not in AS_THE_LINK_READS


def test_no_moved_label_leaves_a_chronic_stage_on_an_acute_injury():
    """An acute kidney injury is staged one to three, never four or five."""
    for row in AS_THE_LABEL_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        said = json.dumps(visit, ensure_ascii=False).lower()
        for place in range(len(said)):
            if said.startswith("acute kidney injury", place):
                after = said[place:place + 160]
                assert "stage 4" not in after and "stage 5" not in after \
                    and "stage 3b" not in after, (row.mrn, row.at, after[:90])


def test_every_retyped_history_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        written = str(visit["note"]["note"][row.field])
        assert row.was not in written, (row.mrn, row.at, row.field)
        assert row.instead in written, (row.mrn, row.at, row.field)


def test_no_retyped_passage_overlaps_the_reading_that_replaces_it():
    for row in AS_THE_LABEL_READS + AS_THE_PASSAGE_READS:
        assert row.was not in row.instead or "chronic kidney disease" in row.instead.lower()
        assert row.instead not in row.was


def test_a_chronic_illness_has_lasted_three_months():
    assert A_CHRONIC_ILLNESS_HAS_LASTED_DAYS == 90


def test_a_filtration_rate_is_read_against_sixty():
    assert the_kidney_reading_in(
        {"name": "eGFR", "observed_value": "60 mL/min/1.73m2"}) is True
    assert the_kidney_reading_in(
        {"name": "eGFR", "observed_value": "59 mL/min/1.73m2"}) is False


def test_a_creatinine_is_read_in_either_unit():
    assert the_kidney_reading_in({"name": "Creatinine", "observed_value": "1.2 mg/dL"}) is True
    assert the_kidney_reading_in({"name": "Creatinine", "observed_value": "1.3 mg/dL"}) is False
    assert the_kidney_reading_in({"name": "Creatinine", "observed_value": "106 umol/L"}) is True
    assert the_kidney_reading_in({"name": "Creatinine", "observed_value": "107 umol/L"}) is False


def test_a_result_that_does_not_measure_the_kidney_says_nothing():
    assert the_kidney_reading_in({"name": "Haemoglobin", "observed_value": "9.2 g/dL"}) is None
    assert the_kidney_reading_in({"name": "Creatinine", "observed_value": "unreadable"}) is None
    assert the_kidney_reading_in({"name": "Creatinine Clearance", "observed_value": "40"}) is None


def _a_visit(offset, at, rate=None, coded=()):
    panels = ([{"panel_name": "Renal", "metrics": [
        {"name": "Estimated Glomerular Filtration Rate",
         "observed_value": f"{rate} mL/min/1.73m2"}]}] if rate is not None else [])
    return {"metadata": {"date_offset": offset, "event_index": at, "mrn_no": "PT000000",
                         "diagnoses": [{"name": one, "icd10_code": "N18"} for one in coded]},
            "lab_results": panels}


def test_the_gap_is_to_the_nearest_earlier_working_kidney():
    visits = [_a_visit("-400 days", 1, 95), _a_visit("-120 days", 2, 88),
              _a_visit("-60 days", 3, 12)]
    assert the_days_a_normal_kidney_was_last_measured(visits, visits[2]) == 60.0


def test_a_record_that_never_measured_a_working_kidney_has_no_gap():
    visits = [_a_visit("-400 days", 1, 12), _a_visit("-60 days", 2, 11)]
    assert the_days_a_normal_kidney_was_last_measured(visits, visits[1]) is None


def test_a_plain_chronic_label_beside_a_working_kidney_is_not_reported():
    emr = {"PT000000": [_a_visit("-120 days", 1, 95),
                        _a_visit("-60 days", 2, 88, ("Chronic kidney disease",))]}
    assert the_failures_the_dates_deny(emr) == []


def test_a_plain_chronic_label_beside_a_failing_kidney_is_reported():
    emr = {"PT000000": [_a_visit("-120 days", 1, 95),
                        _a_visit("-60 days", 2, 20, ("Chronic kidney disease",))]}
    assert the_failures_the_dates_deny(emr) == [("PT000000", 2, 60.0)]


def test_a_chronic_failure_three_months_after_a_working_kidney_is_not_reported():
    emr = {"PT000000": [_a_visit("-200 days", 1, 95),
                        _a_visit("-60 days", 2, 12,
                                 ("Chronic kidney disease with uraemia and hyperkalaemia",))]}
    assert the_failures_the_dates_deny(emr) == []


def test_a_label_naming_the_injury_is_not_reported():
    emr = {"PT000000": [_a_visit("-120 days", 1, 95),
                        _a_visit("-60 days", 2, 12,
                                 ("Acute kidney injury on chronic kidney disease, with uraemia "
                                  "and hyperkalaemia",))]}
    assert the_failures_the_dates_deny(emr) == []
