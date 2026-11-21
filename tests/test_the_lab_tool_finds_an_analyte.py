"""`retrieve_lab_result` answers for an analyte as well as for a panel, with the values the record holds.

Covers `sandbox.api.lab_orders_answering` and the matching helpers in `data.lab_panels`. The orders are
built from the sandbox's own row classes, so nothing here needs the database file.
"""

import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.lab_panels import analyte_spellings, metric_is, metric_mentions, panel_is_named
from sandbox import api, db


def _metric(name, value, reference, abnormal=False):
    return db.LabMetric(report_id=1, position=0, name=name, observed_value=value,
                        reference_range=reference, is_abnormal=abnormal)


def _order(order_id, panel, *metrics, day=1):
    report = SimpleNamespace(id=order_id, panel_name=panel, specimen="Whole Blood / Serum",
                             metrics=list(metrics))
    event = SimpleNamespace(event_index=order_id, occurred_at=datetime(2025, 3, day), lab_results=[report])
    return event


def _patient(*events):
    return SimpleNamespace(mrn_no="PT1", emr=list(events))


FULL_BLOOD_COUNT = ("Full Blood Count", _metric("Hemoglobin", "9.1 g/dL", "11.5-16.5 g/dL", True),
                    _metric("White Blood Cell Count", "8.9 x10^9/L", "4.0-11.0 x10^9/L"))
PATIENT = _patient(
    _order(1, *FULL_BLOOD_COUNT, day=1),
    _order(2, "Full Blood Count", _metric("Hb", "10.4 g/dL", "11.5-16.5 g/dL", True), day=20),
    _order(3, "Electrolytes and Renal Function", _metric("Serum Creatinine", "0.7 mg/dL", "0.6-1.2 mg/dL"), day=21),
    _order(4, "Glycated Haemoglobin", _metric("Hemoglobin A1c", "8.4 %", "4.0-5.6 %", True), day=22),
    _order(5, "HBV Serology", _metric("HBsAg", "Positive", "Negative", True), day=23),
)


def _names(rows):
    return [metric["name"] for row in rows for metric in row["metrics"]]


# ---- an analyte --------------------------------------------------------------------------------


@pytest.mark.parametrize("asked", ["haemoglobin", "hemoglobin", "Hb", "HGB", "HAEMOGLOBIN", " Haemoglobin "])
def test_an_analyte_is_found_under_any_usual_spelling(asked):
    assert _names(api.lab_orders_answering(PATIENT, asked)) == ["Hemoglobin", "Hb"]


def test_an_analyte_answers_with_only_its_own_result_not_the_whole_panel():
    first = api.lab_orders_answering(PATIENT, "haemoglobin")[0]
    assert [metric["name"] for metric in first["metrics"]] == ["Hemoglobin"]


def test_an_analyte_result_carries_its_unit_range_and_flag():
    metric = api.lab_orders_answering(PATIENT, "Hb")[0]["metrics"][0]
    assert (metric["observed_value"], metric["reference_range"], metric["is_abnormal"]) == (
        "9.1 g/dL", "11.5-16.5 g/dL", True)


def test_an_analyte_is_found_across_every_visit_in_the_order_of_the_chart():
    assert [row["order_id"] for row in api.lab_orders_answering(PATIENT, "haemoglobin")] == [1, 2]


@pytest.mark.parametrize("recorded", ["Hemoglobin (g/dL)", "Hemoglobin (Hb)", "Complete Blood Count - Hemoglobin", "HGB"])
def test_an_analyte_recorded_with_a_heading_or_a_bracket_is_still_found(recorded):
    patient = _patient(_order(1, "Full Blood Count", _metric(recorded, "12 g/dL", "11.5-16.5 g/dL")))
    assert _names(api.lab_orders_answering(patient, "haemoglobin")) == [recorded]


def test_an_analyte_does_not_pull_in_a_different_one_that_shares_its_word():
    patient = _patient(_order(1, "Panel", _metric("Carboxyhaemoglobin", "2 %", "0-3 %"),
                              _metric("Hemoglobin A1c", "6 %", "4-5.6 %"), _metric("Faecal haemoglobin", "5", "<10")))
    assert api.lab_orders_answering(patient, "haemoglobin") == []


def test_an_abbreviation_does_not_match_inside_another_panels_name():
    assert [row["panel_name"] for row in api.lab_orders_answering(PATIENT, "Hb")] == ["Full Blood Count"] * 2


def test_an_analyte_the_tables_do_not_know_is_matched_as_written():
    assert _names(api.lab_orders_answering(PATIENT, "HBsAg")) == ["HBsAg"]


def test_a_word_inside_a_recorded_name_is_found_when_nothing_else_answers():
    assert _names(api.lab_orders_answering(PATIENT, "a1c")) == ["Hemoglobin A1c"]


def test_an_analyte_the_record_never_holds_answers_with_nothing():
    assert api.lab_orders_answering(PATIENT, "ferritin") == []


# ---- a panel -----------------------------------------------------------------------------------


@pytest.mark.parametrize("asked", ["Full Blood Count", "full blood count", "FBC", "CBC", "blood count"])
def test_a_panel_answers_with_every_result_it_reported(asked):
    first = api.lab_orders_answering(PATIENT, asked)[0]
    assert [metric["name"] for metric in first["metrics"]] == ["Hemoglobin", "White Blood Cell Count"]


@pytest.mark.parametrize("asked", ["lft", "lipids", "tft", "u&e"])
def test_a_panel_abbreviation_names_only_its_own_panel(asked):
    assert not panel_is_named(asked, "Full Blood Count")


def test_a_panel_is_named_by_whole_words_only():
    assert not panel_is_named("hb", "HBV Serology") and panel_is_named("serology", "HBV Serology")


# ---- no question, and the date bounds ----------------------------------------------------------


def test_asking_for_nothing_returns_every_order_with_its_results():
    rows = api.lab_orders_answering(PATIENT, None)
    assert [row["order_id"] for row in rows] == [1, 2, 3, 4, 5] and all(row["metrics"] for row in rows)


def test_a_patient_with_no_orders_has_none():
    assert api.lab_orders_answering(_patient(), "haemoglobin") == []


def test_the_endpoint_applies_the_date_bounds_to_an_analyte(monkeypatch):
    monkeypatch.setattr(api, "get_patient", lambda *_: PATIENT)
    app = api.app
    app.dependency_overrides[api.get_session] = lambda: None
    try:
        asked = TestClient(app).get("/patients/PT1/lab-orders",
                                    params={"test_name": "haemoglobin", "date_from": "2025-03-10"})
    finally:
        app.dependency_overrides.clear()
    assert [row["order_id"] for row in asked.json()] == [2]


# ---- the spelling tables -----------------------------------------------------------------------


def test_every_spelling_of_haemoglobin_is_one_set():
    assert analyte_spellings("Hb") == analyte_spellings("haemoglobin") >= {"hb", "hgb", "hemoglobin"}


def test_a_name_the_tables_do_not_know_is_only_itself():
    assert analyte_spellings("Ferritin") == {"ferritin"}


def test_a_metric_is_one_of_an_analytes_spellings():
    assert metric_is(analyte_spellings("hb"), "Hemoglobin (Hb)") and not metric_is(analyte_spellings("hb"), "HbA1c")


def test_a_mention_needs_whole_words():
    assert metric_mentions("a1c", "Hemoglobin A1c") and not metric_mentions("a1", "Hemoglobin A1c")


def test_a_glucose_recorded_with_a_qualifier_is_found():
    patient = _patient(_order(1, "Random Glucose and HbA1c", _metric("Random glucose", "15.0 mmol/L", "3.9-7.8 mmol/L", True)))
    assert _names(api.lab_orders_answering(patient, "glucose")) == ["Random glucose"]


def test_a_glycated_haemoglobin_is_asked_for_by_its_own_names():
    patient = _patient(_order(1, "HbA1c", _metric("HbA1c", "8.4 %", "4.0-5.6 %", True)))
    assert [_names(api.lab_orders_answering(patient, asked)) for asked in ("hba1c", "A1c")] == [["HbA1c"]] * 2


def test_haemoglobin_is_not_a_glycated_haemoglobin():
    patient = _patient(_order(1, "HbA1c", _metric("HbA1c", "8.4 %", "4.0-5.6 %", True)))
    assert api.lab_orders_answering(patient, "haemoglobin") == []


# ---- an analyte recorded with a sample, a state, a unit or a time added ----------------------------


def _found_in(recorded: str, asked: str) -> bool:
    patient = _patient(_order(1, "Panel", _metric(recorded, "5.1", "3.9-5.5")))
    return bool(api.lab_orders_answering(patient, asked))


@pytest.mark.parametrize("recorded", ["Glucose, fasting", "Fasting Plasma Glucose", "Capillary Glucose",
                                      "Glucose 06:00", "Glucose (fasting)", "Capillary blood glucose at 18:00",
                                      "Glucose (random)", "Fasting glucose"])
@pytest.mark.parametrize("asked", ["glucose", "blood glucose", "blood sugar"])
def test_every_blood_glucose_the_record_names_is_found_by_its_plain_name(recorded, asked):
    assert _found_in(recorded, asked)


def test_a_urine_glucose_is_not_a_blood_glucose():
    assert not _found_in("Urine Glucose", "blood glucose")


@pytest.mark.parametrize("asked", ["WCC", "wbc", "white cell count"])
def test_a_white_cell_count_is_found_by_its_three_common_names(asked):
    assert _found_in("White Blood Cell Count", asked)


def test_creat_is_a_creatinine():
    assert _found_in("Serum Creatinine", "Creat") and _found_in("Creatinine", "Creat")


@pytest.mark.parametrize("recorded", ["C-Reactive Protein", "C‑Reactive Protein (CRP)", "CRP"])
def test_a_crp_is_found_by_its_abbreviation(recorded):
    assert _found_in(recorded, "crp")


@pytest.mark.parametrize("recorded", ["CD4 Count", "CD4+ T-lymphocyte count", "CD4 Lymphocyte Count"])
def test_a_cd4_count_is_found_by_either_name(recorded):
    assert _found_in(recorded, "cd4") and _found_in(recorded, "cd4 count")


@pytest.mark.parametrize(("recorded", "asked"), [
    ("Direct Bilirubin", "bilirubin"), ("Urine Albumin-Creatinine Ratio", "creatinine"),
    ("Urine Protein-Creatinine Ratio", "creatinine"), ("Glucose tolerance 2 hour", "glucose"),
    ("Faecal haemoglobin", "haemoglobin")])
def test_a_different_measurement_that_shares_a_word_is_not_the_analyte(recorded, asked):
    assert not _found_in(recorded, asked)


def test_a_name_with_only_a_clock_time_besides_the_analyte_is_the_analyte():
    assert metric_is(analyte_spellings("glucose"), "Glucose 14:00")


def test_a_name_that_is_only_qualifiers_is_not_an_analyte():
    assert not metric_is(analyte_spellings("glucose"), "Fasting 06:00")
