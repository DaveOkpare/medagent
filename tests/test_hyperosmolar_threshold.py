"""Giving a hyperosmolar hyperglycaemic state the glucose that defines it."""

import pytest

from sampling.meet_the_hyperosmolar_threshold import meet, names_the_state


def visit(index: int, diagnosis: str, *glucoses: str, sodium: str = "", osmolality: str = "") -> dict:
    metrics = [{"name": "Glucose", "observed_value": written} for written in glucoses]
    if sodium:
        metrics.append({"name": "Sodium", "observed_value": sodium})
    if osmolality:
        metrics.append({"name": "Serum Osmolality", "observed_value": osmolality})
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": "-6 months",
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"assessment": diagnosis}},
            "lab_results": [{"panel_name": "Comprehensive Metabolic Panel", "day": 1, "metrics": metrics}]}


PATIENT = {"mrn_no": "PT1", "age": 61, "sex": "M"}
STATE = "Hyperosmolar hyperglycaemic state in type 2 diabetes"


# ---- which visits are read ------------------------------------------------------------------------


def test_the_diagnosis_is_read_from_the_visit_s_own_diagnoses():
    assert names_the_state(visit(1, STATE, "24.6 mmol/L"))
    assert not names_the_state(visit(1, "Diabetic ketoacidosis", "24.6 mmol/L"))


def test_a_glucose_that_already_meets_the_threshold_is_left_alone():
    events = [visit(1, STATE, "620 mg/dL")]
    assert meet(PATIENT, events) == 0
    assert events[0]["lab_results"][0]["metrics"][0]["observed_value"] == "620 mg/dL"


# ---- lifting it -----------------------------------------------------------------------------------


def test_a_glucose_below_the_threshold_is_lifted_above_it():
    events = [visit(1, STATE, "24.6 mmol/L")]
    assert meet(PATIENT, events) == 1
    lifted = float(events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert 34.0 <= lifted <= 50.0


def test_the_readings_after_it_are_carried_up_by_the_same_proportion():
    """A glucose coming down on treatment still comes down by the same steps."""
    events = [visit(1, STATE, "24.6 mmol/L", "18.0 mmol/L", "12.0 mmol/L")]
    meet(PATIENT, events)
    held = [float(m["observed_value"].split()[0]) for m in events[0]["lab_results"][0]["metrics"]]
    assert held[0] > held[1] > held[2]
    assert held[1] / held[0] == pytest.approx(18.0 / 24.6, rel=0.01)


def test_the_osmolality_follows_the_sodium_and_the_glucose():
    events = [visit(1, STATE, "24.6 mmol/L", sodium="140 mmol/L", osmolality="300 mOsm/kg")]
    meet(PATIENT, events)
    metrics = {m["name"]: m["observed_value"] for m in events[0]["lab_results"][0]["metrics"]}
    glucose = float(metrics["Glucose"].split()[0])
    assert float(metrics["Serum Osmolality"].split()[0]) == pytest.approx(2 * 140 + glucose, abs=1)


def test_the_figure_varies_with_the_patient():
    """It replaces one number repeated across forty records, so what matters is the spread."""
    drawn = set()
    for number in range(20):
        events = [visit(1, STATE, "24.6 mmol/L")]
        meet({**PATIENT, "mrn_no": f"PT{number:06d}"}, events)
        drawn.add(events[0]["lab_results"][0]["metrics"][0]["observed_value"])
    assert len(drawn) >= 10


def test_meeting_it_twice_changes_nothing_more():
    events = [visit(1, STATE, "24.6 mmol/L")]
    meet(PATIENT, events)
    assert meet(PATIENT, events) == 0
