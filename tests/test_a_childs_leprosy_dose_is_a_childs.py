"""A young child's leprosy treatment is dosed at the band WHO writes for that age.

Two children under ten, weighing 15.7 and 16.8 kg, were taking the ten-to-fourteen band -- rifampicin
450 mg monthly and dapsone 50 mg daily -- for twelve months. Under ten the regimen is dosed by
weight, and six orders, five passages and four highlights now say so.
"""

import json
import pathlib

from sampling.let_a_childs_leprosy_dose_be_a_childs import (
    AS_THE_HIGHLIGHT_READS,
    AS_THE_ORDER_READS,
    AS_THE_PASSAGE_READS,
    A_CLOFAZIMINE_TWICE_A_WEEK,
    A_DAPSONE_FOR_A_SMALL_CHILD,
    A_RIFAMPICIN_FOR_A_SMALL_CHILD,
    LEPROSY_DIAGNOSES,
    OF_THOSE_BELOW_THE_BAND,
    OF_THOSE_IN_A_CHILD,
    THE_BAND_RUNS_FROM,
    TWICE_WEEKLY,
    the_highlight_settled,
    the_order_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# The one child in the ten-to-fourteen band, who keeps it: twelve years old and 45 kg.
THE_CHILD_THE_BAND_FITS = "PT000308"


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_leprosy_visits():
    """Every visit coding a leprosy, as (mrn, age, encounter)."""
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            for encounter in emr.get(str(patient["mrn_no"])) or ():
                if any("leprosy" in str(one.get("name") or "").lower()
                       for one in (encounter.get("metadata") or {}).get("diagnoses") or ()):
                    yield str(patient["mrn_no"]), patient.get("age"), encounter


def test_no_child_under_ten_is_left_on_a_band_dose():
    for mrn, age, encounter in _the_leprosy_visits():
        if not isinstance(age, (int, float)) or age >= THE_BAND_RUNS_FROM:
            continue
        for order in encounter.get("medications") or ():
            named = str(order.get("drug_name") or "").lower()
            if named == "rifampicin":
                assert order["dosage"] == A_RIFAMPICIN_FOR_A_SMALL_CHILD, mrn
            if named == "dapsone":
                assert order["dosage"] == A_DAPSONE_FOR_A_SMALL_CHILD, mrn
            if named == "clofazimine":
                assert order["frequency"] == TWICE_WEEKLY, mrn


def test_the_corpus_still_holds_the_leprosy_class_the_docstring_counted():
    assert len(list(_the_leprosy_visits())) == LEPROSY_DIAGNOSES


def test_three_of_the_fifteen_leprosy_visits_are_a_childs():
    children = {mrn for mrn, age, _ in _the_leprosy_visits()
                if isinstance(age, (int, float)) and age < 15}
    assert len(children) == OF_THOSE_IN_A_CHILD


def test_only_two_children_were_below_the_band():
    below = {mrn for mrn, age, _ in _the_leprosy_visits()
             if isinstance(age, (int, float)) and age < THE_BAND_RUNS_FROM}
    assert len(below) == OF_THOSE_BELOW_THE_BAND


def test_the_twelve_year_old_keeps_the_band_dose():
    _, emr = _cohort("main")
    orders = {one["drug_name"]: one for encounter in emr[THE_CHILD_THE_BAND_FITS]
              for one in encounter.get("medications") or ()}
    assert orders["rifampicin"]["dosage"] == 450.0
    assert orders["dapsone"]["dosage"] == 50.0


def test_the_adults_keep_the_adult_regimen():
    for mrn, age, encounter in _the_leprosy_visits():
        if not isinstance(age, (int, float)) or age < 15:
            continue
        for order in encounter.get("medications") or ():
            if str(order.get("drug_name") or "").lower() == "rifampicin":
                assert order["dosage"] == 600.0, mrn


def test_every_order_the_roster_names_has_moved():
    for row in AS_THE_ORDER_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        order = next(one for one in encounter["medications"]
                     if str(one["drug_name"]).lower() == row.drug)
        assert order["dosage"] == row.instead
        assert order["frequency"] == row.frequency


def test_every_passage_reciting_the_regimen_has_followed():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_every_highlight_reciting_the_dose_has_followed():
    for row in AS_THE_HIGHLIGHT_READS:
        patients, _ = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        planned = next(one for one in patient["expected_event_timeline"]
                       if one.get("event_index") == row.at)
        highlights = planned["key_highlights"]["medication_highlights"]
        assert row.instead in highlights
        assert row.was not in highlights


def test_the_clofazimine_keeps_its_dose_and_moves_only_its_schedule():
    clofazimine = next(row for row in AS_THE_ORDER_READS if row.drug == "clofazimine")
    assert clofazimine.was == clofazimine.instead == A_CLOFAZIMINE_TWICE_A_WEEK
    assert clofazimine.frequency == TWICE_WEEKLY


def test_an_order_already_moved_is_left_alone():
    row = next(one for one in AS_THE_ORDER_READS if one.drug == "clofazimine")
    encounters = [{"metadata": {"event_index": row.at},
                   "medications": [{"drug_name": "clofazimine", "dosage": row.instead,
                                    "frequency": row.frequency}]}]
    assert the_order_settled(encounters, row) == 0


def test_a_record_without_the_visit_is_left_alone():
    assert the_order_settled([], AS_THE_ORDER_READS[0]) == 0
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
    assert the_highlight_settled({}, AS_THE_HIGHLIGHT_READS[0]) == 0


def test_a_highlight_list_without_the_row_is_left_alone():
    row = AS_THE_HIGHLIGHT_READS[0]
    patient = {"expected_event_timeline": [{"event_index": row.at,
                                            "key_highlights": {"medication_highlights": []}}]}
    assert the_highlight_settled(patient, row) == 0
