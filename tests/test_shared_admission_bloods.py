"""Taking the old template's septic pair off the admissions that were never septic."""

import pytest

from sampling.vary_shared_admission_bloods import redraw, templates_carried_by


def panel(name: str, day: int, *metrics: dict) -> dict:
    return {"panel_name": name, "specimen": "Whole Blood / Serum", "day": day, "metrics": list(metrics)}


def metric(name: str, written: str) -> dict:
    return {"name": name, "observed_value": written, "reference_range": "", "is_abnormal": True}


def admission(*panels: dict, condition: str = "Parkinson's disease") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": 3, "date_offset": "-9 months",
                         "setting": "Inpatient Ward", "linked_condition": condition, "diagnoses": []},
            "lab_results": list(panels)}


PATIENT = {"mrn_no": "PT1", "age": 52, "sex": "M"}
TEMPLATED = (metric("Haemoglobin", "9.4 g/dL"), metric("White Blood Cell Count", "16.8 x10^9/L"))


# ---- which admissions carry it --------------------------------------------------------------------


def test_the_pair_on_the_admission_day_is_the_template():
    assert templates_carried_by(admission(panel("Full Blood Count", 1, *TEMPLATED)))


def test_either_number_on_its_own_is_one_a_patient_can_have():
    assert not templates_carried_by(admission(panel("Full Blood Count", 1, metric("Haemoglobin", "9.4 g/dL"))))


def test_the_pair_on_a_later_day_is_not_the_admission_day():
    assert not templates_carried_by(admission(panel("Full Blood Count", 3, *TEMPLATED)))


# ---- redrawing it ---------------------------------------------------------------------------------


def test_the_admission_day_is_redrawn_from_the_patient_s_own_band():
    """A Parkinson's admission was never anaemic, so the haemoglobin sits in a 52-year-old man's band."""
    event = admission(panel("Full Blood Count", 1, *TEMPLATED))
    assert redraw(PATIENT, event) == 2
    written = event["lab_results"][0]["metrics"][0]["observed_value"]
    assert written != "9.4 g/dL"
    assert 13.0 <= float(written.split()[0]) <= 17.0


def test_a_haemoglobin_recovering_keeps_the_grams_it_gained():
    event = admission(panel("Full Blood Count", 1, metric("Haemoglobin", "9.4 g/dL")),
                      panel("Full Blood Count", 3, metric("Haemoglobin", "10.2 g/dL")),
                      TEMPLATED[1] and panel("Admission Screen", 1, TEMPLATED[1]))
    redraw(PATIENT, event)
    first = float(event["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    later = float(event["lab_results"][1]["metrics"][0]["observed_value"].split()[0])
    assert later >= first


def test_a_leucocytosis_settling_keeps_its_ratio_rather_than_its_gap():
    """Shifting a white cell count by the same amount as day one made it neutropenic by day five."""
    event = admission(panel("Full Blood Count", 1, *TEMPLATED),
                      panel("Full Blood Count", 3, metric("White Blood Cell Count", "12.0 x10^9/L")),
                      panel("Full Blood Count", 5, metric("White Blood Cell Count", "9.5 x10^9/L")))
    redraw(PATIENT, event)
    counts = [float(event["lab_results"][place]["metrics"][-1]["observed_value"].split()[0])
              for place in (0, 1, 2)]
    assert counts[0] > counts[1] > counts[2]
    assert counts[-1] >= 1.0


def test_the_unit_and_the_decimals_are_written_as_they_were():
    event = admission(panel("Full Blood Count", 1, *TEMPLATED))
    redraw(PATIENT, event)
    haemoglobin, white = (m["observed_value"] for m in event["lab_results"][0]["metrics"])
    assert haemoglobin.endswith(" g/dL") and white.endswith(" x10^9/L")


def test_a_result_with_no_number_in_it_is_left_alone():
    event = admission(panel("Full Blood Count", 1, TEMPLATED[0], TEMPLATED[1],
                            metric("Haemoglobin", "not done")))
    redraw(PATIENT, event)
    assert event["lab_results"][0]["metrics"][2]["observed_value"] == "not done"


def test_the_electrolyte_column_is_a_template_too():
    """It surfaced once the screen took its electrolytes from the panel beside it."""
    event = admission(panel("Electrolytes and Renal Function", 1,
                            metric("Sodium", "131 mmol/L"), metric("Potassium", "3.2 mmol/L"),
                            metric("Creatinine", "162 umol/L"),
                            metric("Random blood glucose", "3.1 mmol/L")))
    assert len(templates_carried_by(event)) == 1
    assert redraw(PATIENT, event) == 4
    assert event["lab_results"][0]["metrics"][0]["observed_value"] != "131 mmol/L"
