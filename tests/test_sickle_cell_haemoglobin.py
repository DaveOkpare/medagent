"""Giving a patient with sickle cell disease the haemoglobin the disease leaves them."""

import pytest

from sampling.hold_sickle_cell_haemoglobin import has_sickle_cell_disease, hold

DISEASE = {"mrn_no": "PT1", "age": 24, "sex": "F",
           "medical_conditions": ["Sickle Cell Disease", "Hypertension"]}
TRAIT = {"mrn_no": "PT2", "age": 24, "sex": "F", "medical_conditions": ["Sickle cell trait"]}


def visit(index: int, panels: list, note: str = "Routine review.") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": "-3 months",
                         "diagnoses": [{"name": "Sickle cell disease"}]},
            "note": {"note": {"assessment": note}}, "lab_results": panels}


def panel(day, *metrics) -> dict:
    return {"panel_name": "Full Blood Count", "day": day,
            "metrics": [{"name": name, "observed_value": written} for name, written in metrics]}


# ---- whose record is read -------------------------------------------------------------------------


def test_the_disease_is_read_and_the_trait_is_not():
    """Somebody with sickle cell trait has a normal haemoglobin and nothing to correct."""
    assert has_sickle_cell_disease(DISEASE)
    assert not has_sickle_cell_disease(TRAIT)


# ---- redrawing the haemoglobin --------------------------------------------------------------------


def test_a_haemoglobin_too_high_for_the_disease_is_redrawn_into_its_band():
    events = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))])]
    assert hold(DISEASE, events) == 1
    held = float(events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert 6.5 <= held <= 9.5


def test_a_haemoglobin_the_disease_allows_is_left_alone():
    events = [visit(1, [panel(1, ("Haemoglobin", "8.2 g/dL"))])]
    assert hold(DISEASE, events) == 0


def test_a_transfused_visit_is_allowed_the_higher_band_a_transfusion_produces():
    events = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))],
                    note="Two units of packed red cells transfused.")]
    hold(DISEASE, events)
    held = float(events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert 8.5 <= held <= 10.5


def test_a_haemoglobin_of_eleven_after_a_transfusion_is_left_alone():
    events = [visit(1, [panel(1, ("Haemoglobin", "11.0 g/dL"))],
                    note="Two units of packed red cells transfused.")]
    assert hold(DISEASE, events) == 0


def test_a_haemoglobin_climbing_across_an_admission_still_climbs():
    events = [visit(1, [panel(1, ("Haemoglobin", "16.4 g/dL")), panel(3, ("Haemoglobin", "16.8 g/dL")),
                        panel(5, ("Haemoglobin", "17.0 g/dL"))])]
    hold(DISEASE, events)
    held = [float(p["metrics"][0]["observed_value"].split()[0]) for p in events[0]["lab_results"]]
    assert held[0] < held[1] < held[2]


def test_the_haematocrit_is_put_at_three_times_the_haemoglobin():
    """Scaling it instead keeps whatever disagreement was already there, and some was gross."""
    events = [visit(1, [panel(1, ("Haemoglobin", "16.4 g/dL"), ("Haematocrit", "28.2 %"))])]
    hold(DISEASE, events)
    haemoglobin, haematocrit = (float(m["observed_value"].split()[0])
                                for m in events[0]["lab_results"][0]["metrics"])
    assert haematocrit == pytest.approx(haemoglobin * 3, rel=0.01)


def test_a_haemoglobin_written_per_litre_is_written_back_per_litre():
    events = [visit(1, [panel(1, ("Haemoglobin", "131 g/L"))])]
    hold(DISEASE, events)
    written = events[0]["lab_results"][0]["metrics"][0]["observed_value"]
    assert written.endswith(" g/L")
    assert 65 <= float(written.split()[0]) <= 95


def test_two_patients_do_not_share_a_figure():
    first = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))])]
    second = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))])]
    hold(DISEASE, first)
    hold({**DISEASE, "mrn_no": "PT9"}, second)
    assert (first[0]["lab_results"][0]["metrics"][0]["observed_value"]
            != second[0]["lab_results"][0]["metrics"][0]["observed_value"])


def test_holding_twice_changes_nothing_more():
    events = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))])]
    hold(DISEASE, events)
    assert hold(DISEASE, events) == 0
