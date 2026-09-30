"""Restating a serial laboratory report in the shape the record reads."""

from collections import Counter

from sampling.normalize_serial_labs import (imaging_report, normalize_reports, normalized,
                                            _name_and_unit)


def test_a_panel_named_under_test_name_gets_its_canonical_name():
    report = {"test_name": "Full Blood Count", "panel_name": "None",
              "results": {"Hb_g_dL": 12.5}, "specimen": "Whole Blood / Serum"}
    assert normalized(report)["panel_name"] == "Full Blood Count"


def test_an_ampersand_still_names_the_same_panel():
    report = {"test": "Electrolytes & Renal Function", "panel_name": "None",
              "results": {"Sodium_mmol_L": 138}}
    assert normalized(report)["panel_name"] == "Electrolytes and Renal Function"


def test_a_result_keyed_with_its_unit_becomes_a_metric():
    report = {"panel": "Full Blood Count", "panel_name": "None", "values": {"WBC_x10^9_per_L": 9.0}}
    metric = normalized(report)["metrics"][0]
    assert metric["name"] == "White Blood Cell Count"
    assert metric["observed_value"] == "9.0 x10⁹/L"


def test_a_panel_written_as_one_sentence_becomes_one_metric_per_analyte():
    report = {"panel": "Full Blood Count", "panel_name": "None",
              "values": "Hb 12.5 g/dL, WBC 9.0 x10^9/L"}
    assert [metric["name"] for metric in normalized(report)["metrics"]] == [
        "Haemoglobin", "White Blood Cell Count"]


def test_analytes_written_as_their_own_keys_become_metrics():
    report = {"panel": "Electrolytes and Renal Function", "panel_name": "None",
              "potassium_mmol_L": 4.2, "creatinine_umol_L": 85, "day": 1, "time": "08:00"}
    settled = normalized(report)
    assert [metric["name"] for metric in settled["metrics"]] == ["Potassium", "Creatinine"]
    assert settled["clock_time"] == "08:00"
    assert settled["day"] == 1


def test_a_reference_range_per_analyte_is_kept():
    report = {"test": "Full Blood Count", "panel_name": "None", "results": {"WBC_x10^9_L": 13.5},
              "reference": {"WBC": "4.0-11.0"}}
    assert normalized(report)["metrics"][0]["reference_range"] == "4.0-11.0"


def test_a_reference_range_written_as_a_sentence_is_read_per_analyte():
    report = {"test_name": "Full Blood Count", "panel_name": "None", "result": {"WBC": "15.0"},
              "reference_range": "WBC 4.0-11.0; Platelets 150-400"}
    assert normalized(report)["metrics"][0]["reference_range"] == "4.0-11.0"


def test_a_value_that_already_carries_its_unit_is_not_given_a_second():
    report = {"test_name": "Full Blood Count", "panel_name": "None",
              "result": {"WBC": "13.5 x10^9/L"}}
    assert normalized(report)["metrics"][0]["observed_value"] == "13.5 x10^9/L"


def test_an_imaging_study_is_not_read_as_a_panel():
    report = {"modality": "Digital Radiography (X-Ray)", "anatomical_site": "Chest", "view": "PA",
              "description": "Hyperinflated lungs", "clinical_impression": "Acute asthma", "day": 1}
    assert normalized(report) is None
    assert imaging_report(report)["anatomical_site"] == "Chest"


def test_a_report_with_no_readable_results_keeps_an_empty_metric_list():
    assert normalized({"panel": "Serum Albumin", "panel_name": "None"})["metrics"] == []


def test_a_report_already_in_shape_is_left_alone():
    settled = {"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum",
               "metrics": [{"name": "Haemoglobin", "observed_value": "12.5 g/dL"}]}
    events = [{"lab_results": [dict(settled)]}]
    assert normalize_reports(events, Counter()) == 0
    assert events[0]["lab_results"] == [settled]


def test_a_misfiled_imaging_study_moves_to_the_imaging_list():
    events = [{"lab_results": [{"modality": "Ultrasound", "anatomical_site": "Abdomen", "view": "Transverse",
                                "description": "Free fluid", "clinical_impression": "Ascites"}],
               "imaging_results": []}]
    assert normalize_reports(events, Counter()) == 1
    assert events[0]["lab_results"] == []
    assert events[0]["imaging_results"][0]["modality"] == "Ultrasound"


def test_a_key_naming_no_unit_keeps_the_value_as_written():
    assert _name_and_unit("pH") == ("pH", "")


def test_the_longest_unit_suffix_wins():
    assert _name_and_unit("creatinine_mg_per_dL") == ("creatinine", "mg/dL")
