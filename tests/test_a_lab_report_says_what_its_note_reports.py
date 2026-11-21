"""A lab report says what its note reports.

Covers `let_a_lab_report_say_what_its_note_reports`.
"""

from sampling.let_a_lab_report_say_what_its_note_reports import (
    correct, the_crp_filled, the_hiv_test_settled, the_shells_removed)


def _visit(event_index, *panels):
    return {"metadata": {"event_index": event_index}, "lab_results": list(panels)}


def test_an_empty_crp_panel_is_given_the_figure_its_note_quotes():
    visits = [_visit(1, {"panel_name": "C‑reactive Protein", "metrics": []})]
    assert the_crp_filled(visits) == 1
    metric = visits[0]["lab_results"][0]["metrics"][0]
    assert (metric["observed_value"], metric["reference_range"], metric["is_abnormal"]) == ("5 mg/L", "0-5 mg/L", False)


def test_a_crp_panel_that_holds_a_result_is_left_alone():
    visits = [_visit(1, {"panel_name": "C‑reactive Protein", "metrics": [{"name": "CRP"}]})]
    assert the_crp_filled(visits) == 0


def test_the_empty_shells_go_and_the_resulted_panel_stays():
    liver = {"panel_name": "Liver Function Tests", "metrics": [{"name": "ALT"}]}
    visits = [_visit(6, {"panel_name": "Complete Blood Count (CBC)", "metrics": []}, liver,
                     {"panel_name": "Blood Type and Screen", "metrics": []})]
    assert the_shells_removed(visits) == 2
    assert visits[0]["lab_results"] == [liver]


def test_a_visit_with_no_empty_panel_loses_nothing():
    visits = [_visit(6, {"panel_name": "Liver Function Tests", "metrics": [{"name": "ALT"}]})]
    assert the_shells_removed(visits) == 0


def test_a_reactive_hiv_test_becomes_the_negative_its_note_reports_and_its_highlight_follows():
    metric = {"name": "HIV-1/2 antibody", "observed_value": "Reactive", "reference_range": "Non-reactive",
              "is_abnormal": True}
    visits = [_visit(3, {"panel_name": "HIV Rapid Test", "metrics": [metric]})]
    entry = {"event_index": 3, "key_highlights": {"lab_highlights": ["HIV Rapid Test: Reactive"]}}
    patient = {"mrn_no": "PT000334", "expected_event_timeline": [entry]}
    assert the_hiv_test_settled(patient, visits) == 1
    assert (metric["observed_value"], metric["is_abnormal"]) == ("Non-reactive", False)
    assert entry["key_highlights"]["lab_highlights"] == ["HIV Rapid Test: Non-reactive"]


def test_another_record_is_not_touched_and_a_settled_record_settles():
    metric = {"name": "HIV-1/2 antibody", "observed_value": "Reactive", "reference_range": "Non-reactive",
              "is_abnormal": True}
    visits = [_visit(3, {"panel_name": "HIV Rapid Test", "metrics": [metric]})]
    assert correct({"mrn_no": "PT000001", "expected_event_timeline": []}, visits) == {}
    assert metric["observed_value"] == "Reactive"
    patient = {"mrn_no": "PT000334", "expected_event_timeline": []}
    assert correct(patient, visits) == {"HIV tests written as the note reports them": 1}
    assert correct(patient, visits) == {}


def test_no_stored_panel_is_an_empty_shell():
    from pathlib import Path

    from data.corpus_files import read

    data_dir = Path(__file__).resolve().parents[1] / "src" / "data"
    empty = [(mrn, visit["metadata"]["event_index"]) for charts_file in ("emr.json", "emr_eval.json")
             for mrn, chart in read(data_dir / charts_file).items() for visit in chart
             for panel in visit["lab_results"] if not panel["metrics"]]
    assert empty == []
