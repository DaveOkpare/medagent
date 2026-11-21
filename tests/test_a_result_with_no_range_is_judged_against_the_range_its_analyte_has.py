"""A result with no range is judged against the range its analyte has.

Covers `let_a_result_with_no_range_be_judged_against_the_range_its_analyte_has`.
"""

from sampling.let_a_result_with_no_range_be_judged_against_the_range_its_analyte_has import (
    ANALYTES, correct, the_band_for, the_results_of_the_visit_judged)


def _metric(name, value, reference="Not stated", flag=False):
    return {"name": name, "observed_value": value, "reference_range": reference, "is_abnormal": flag}


def _visit(*metrics, panel="Arterial Blood Gas"):
    return {"metadata": {"event_index": 1}, "lab_results": [{"panel_name": panel, "metrics": list(metrics)}]}


MAN = {"sex": "M", "age": 47}
WOMAN = {"sex": "F", "age": 47}


def _first(visit):
    return visit["lab_results"][0]["metrics"][0]


def test_a_saturation_of_88_with_no_range_is_given_the_range_and_flagged():
    visit = _visit(_metric("SaO2", "88%"))
    assert the_results_of_the_visit_judged(MAN, visit) == 1
    assert (_first(visit)["reference_range"], _first(visit)["is_abnormal"]) == ("95-100 %", True)


def test_a_normal_lactate_is_given_its_range_and_stays_normal():
    visit = _visit(_metric("Lactate", "1.6 mmol/L"))
    the_results_of_the_visit_judged(MAN, visit)
    assert (_first(visit)["reference_range"], _first(visit)["is_abnormal"]) == ("0.5-2.0 mmol/L", False)


def test_a_white_count_keeps_the_spelling_of_its_own_unit():
    visit = _visit(_metric("White Blood Cell Count", "12.7 x10⁹/L"))
    the_results_of_the_visit_judged(MAN, visit)
    assert _first(visit)["reference_range"] == "4.0-11.0 x10⁹/L"


def test_a_result_written_with_a_multiplication_sign_and_a_narrow_space_is_read():
    visit = _visit(_metric("WBC", "14 ×10⁹/L"))
    assert the_results_of_the_visit_judged(MAN, visit) == 1
    assert _first(visit)["is_abnormal"] is True


def test_a_haemoglobin_takes_the_band_of_its_patients_sex():
    man, woman = _visit(_metric("Haemoglobin", "12.5 g/dL")), _visit(_metric("Haemoglobin", "12.5 g/dL"))
    the_results_of_the_visit_judged(MAN, man)
    the_results_of_the_visit_judged(WOMAN, woman)
    assert (_first(man)["reference_range"], _first(man)["is_abnormal"]) == ("13.0-17.0 g/dL", True)
    assert (_first(woman)["reference_range"], _first(woman)["is_abnormal"]) == ("12.0-16.0 g/dL", False)


def test_a_child_is_not_given_an_adult_haemoglobin_band():
    visit = _visit(_metric("Haemoglobin", "10.5 g/dL"))
    assert the_results_of_the_visit_judged({"sex": "M", "age": 9}, visit) == 0
    assert _first(visit)["reference_range"] == "Not stated"


def test_a_capillary_series_named_by_the_clock_takes_its_band_from_the_panel():
    visit = _visit(_metric("06:00", "24.6 mmol/L"), panel="Capillary Glucose")
    the_results_of_the_visit_judged(WOMAN, visit)
    assert (_first(visit)["reference_range"], _first(visit)["is_abnormal"]) == ("3.9-11.1 mmol/L", True)


def test_a_blood_ketone_series_is_banded_as_a_ceiling():
    visit = _visit(_metric("06:00", "0.3 mmol/L"), _metric("07:00", "3.0 mmol/L"), panel="Blood Ketones")
    the_results_of_the_visit_judged(WOMAN, visit)
    assert [m["is_abnormal"] for m in visit["lab_results"][0]["metrics"]] == [False, True]


def test_a_glucose_in_milligrams_has_its_own_band_and_a_unit_the_table_lacks_is_left():
    mg, odd = _visit(_metric("Glucose", "485 mg/dL")), _visit(_metric("Glucose", "485 mg/L"))
    the_results_of_the_visit_judged(WOMAN, mg)
    assert _first(mg)["reference_range"] == "70-140 mg/dL"
    assert the_results_of_the_visit_judged(WOMAN, odd) == 0


def test_a_result_that_already_has_a_range_is_left_alone():
    visit = _visit(_metric("SaO2", "88%", "90-100 %", True))
    assert the_results_of_the_visit_judged(MAN, visit) == 0


def test_an_analyte_the_table_does_not_know_is_left_alone():
    assert the_results_of_the_visit_judged(MAN, _visit(_metric("Creatinine", "480 umol/L"))) == 0


def test_a_second_run_changes_nothing():
    visit = _visit(_metric("Lactate", "2.8 mmol/L"))
    assert correct(MAN, [visit]) == {"results given the range their analyte has": 1}
    assert correct(MAN, [visit]) == {}


def test_the_band_for_an_unknown_unit_is_none():
    assert the_band_for(ANALYTES[1], MAN, "2.0 mg/dL") is None
