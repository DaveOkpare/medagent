"""A child's alkaline phosphatase is read against a child's band.

Covers `let_a_childs_alkaline_phosphatase_be_read_against_a_childs_band`.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_childs_alkaline_phosphatase_be_read_against_a_childs_band import (
    correct, it_is_an_adults_band, the_childs_band, the_visit_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(value, band="30-120 U/L", flag=True, name="Alkaline Phosphatase"):
    return {"metadata": {"event_index": 1, "date_offset": "-1 month"},
            "lab_results": [{"metrics": [{"name": name, "observed_value": f"{value} U/L",
                                          "reference_range": band, "is_abnormal": flag}]}]}


def _patient(age):
    return {"age": age}


def _metric(visit):
    return visit["lab_results"][0]["metrics"][0]


def test_a_five_year_old_at_300_is_normal_against_a_childs_band():
    visit = _visit(300)
    assert the_visit_settled(_patient(5), visit) == 1
    assert (_metric(visit)["reference_range"], _metric(visit)["is_abnormal"]) == ("100-350 U/L", False)


def test_a_twelve_year_old_is_read_against_the_adolescent_band():
    visit = _visit(140)
    the_visit_settled(_patient(12), visit)
    assert (_metric(visit)["reference_range"], _metric(visit)["is_abnormal"]) == ("50-150 U/L", False)


def test_an_adult_is_left_on_the_adult_band():
    visit = _visit(150)
    assert the_visit_settled(_patient(30), visit) == 0
    assert _metric(visit)["reference_range"] == "30-120 U/L"


def test_a_result_already_on_a_paediatric_band_is_left_alone():
    assert the_visit_settled(_patient(5), _visit(300, "150-350 U/L", False)) == 0


def test_a_result_that_is_high_against_any_band_stays_high():
    visit = _visit(680, "30-130 U/L")
    the_visit_settled(_patient(3), visit)
    assert _metric(visit)["is_abnormal"] is True


def test_a_normal_result_stays_normal_and_a_different_enzyme_is_left_alone():
    visit = _visit(100, flag=False)
    the_visit_settled(_patient(9), visit)
    assert _metric(visit)["is_abnormal"] is False
    assert the_visit_settled(_patient(9), _visit(100, name="ALT")) == 0


def test_the_adult_bands_the_corpus_prints_are_adult_bands():
    for band in ("30-120 U/L", "44-147 U/L", "30-130 U/L", "45-115 U/L", "45-150 U/L"):
        assert it_is_an_adults_band(band)
    for band in ("150-350 U/L", "100-350 U/L", "50-150 U/L", "0-45 U/L", "Not stated"):
        assert not it_is_an_adults_band(band)


def test_the_childs_band_changes_at_ten():
    assert the_childs_band(9.9) == "100-350 U/L" and the_childs_band(10.0) == "50-150 U/L"


def test_a_second_run_changes_nothing():
    visit = _visit(300)
    assert correct(_patient(5), [visit]) == {"alkaline phosphatases read against a child's band": 1}
    assert correct(_patient(5), [visit]) == {}


@lru_cache(maxsize=None)
def _every_record():
    records = []
    for patients_file, charts_file in (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json")):
        charts = read(DATA_DIR / charts_file)
        records += [(patient, charts.get(patient["mrn_no"]) or []) for patient in read(DATA_DIR / patients_file)]
    return tuple(records)


def test_no_stored_child_is_read_against_an_adults_alkaline_phosphatase_band():
    left = [(patient["mrn_no"], visit["metadata"]["event_index"]) for patient, visits in _every_record()
            for visit in visits if the_visit_settled(patient, deepcopy(visit))]
    assert left == []
