"""Putting a floor under a glucose that treatment is bringing down."""

import pytest

from sampling.floor_the_blood_glucose import ABOUT_A_LOW_GLUCOSE, blood_glucoses_in, floored


def panel(name: str, *written: str) -> dict:
    return {"panel_name": name, "day": 1,
            "metrics": [{"name": "Glucose", "observed_value": value} for value in written]}


def visit(*panels: dict, note: str = "Ketoacidosis treated with an insulin infusion.") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": 4, "date_offset": "-2 months",
                         "diagnoses": [{"name": "Diabetic ketoacidosis"}]},
            "note": {"note": {"assessment": note}}, "lab_results": list(panels)}


def values(event: dict) -> list[str]:
    return [m["observed_value"] for p in event["lab_results"] for m in p["metrics"]]


# ---- which readings are read ----------------------------------------------------------------------


def test_a_fluid_that_is_not_blood_is_left_out():
    """A cerebrospinal glucose of 0.3 mmol/L is the textbook finding in bacterial meningitis."""
    event = visit(panel("Cerebrospinal Fluid Analysis", "0.3 mmol/L"))
    assert blood_glucoses_in(event) == []
    assert floored(blood_glucoses_in(event)) == 0


def test_a_visit_about_a_low_glucose_is_not_touched():
    assert ABOUT_A_LOW_GLUCOSE.search("Severe hypoglycaemia with coma (sulfonylurea-related)")
    assert ABOUT_A_LOW_GLUCOSE.search("Cerebral malaria in a child")
    assert not ABOUT_A_LOW_GLUCOSE.search("Diabetic ketoacidosis")


# ---- flooring the fall ----------------------------------------------------------------------------


def test_a_series_driven_through_the_floor_flattens_at_it():
    event = visit(panel("Capillary Blood Glucose", "620 mg/dL", "300 mg/dL", "110 mg/dL",
                        "80 mg/dL", "60 mg/dL", "40 mg/dL", "20 mg/dL", "14 mg/dL"))
    assert floored(blood_glucoses_in(event)) == 5
    held = [float(written.split()[0]) for written in values(event)]
    assert held[:3] == [620, 300, 110]
    assert all(80 <= reading for reading in held[3:])
    assert all(later <= earlier for earlier, later in zip(held[2:], held[3:]))


def test_a_reading_treatment_could_have_produced_stands():
    event = visit(panel("Capillary Blood Glucose", "620 mg/dL", "300 mg/dL", "110 mg/dL"))
    assert floored(blood_glucoses_in(event)) == 0
    assert values(event) == ["620 mg/dL", "300 mg/dL", "110 mg/dL"]


def test_a_low_reading_with_nothing_higher_before_it_is_the_finding_and_stands():
    """Somebody arriving with a glucose of 2.1 mmol/L has hypoglycaemia; it is not an artefact."""
    event = visit(panel("Random Blood Glucose", "2.1 mmol/L"))
    assert floored(blood_glucoses_in(event)) == 0
    assert values(event) == ["2.1 mmol/L"]


def test_the_unit_the_report_used_is_the_unit_it_keeps():
    event = visit(panel("Glucose Monitoring", "18.0 mmol/L", "6.0 mmol/L", "1.0 mmol/L"))
    floored(blood_glucoses_in(event))
    assert values(event)[-1].endswith(" mmol/L")
    assert float(values(event)[-1].split()[0]) >= 4.5


def test_flooring_twice_changes_nothing_more():
    event = visit(panel("Capillary Blood Glucose", "620 mg/dL", "80 mg/dL", "20 mg/dL"))
    floored(blood_glucoses_in(event))
    assert floored(blood_glucoses_in(event)) == 0
