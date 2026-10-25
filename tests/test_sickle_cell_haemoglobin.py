"""Giving a patient with sickle cell disease the haemoglobin the disease leaves them."""

import pytest

from sampling.hold_sickle_cell_haemoglobin import has_sickle_cell_disease, hold
from sampling.restate_what_quotes_a_figure import Restated, the_figure_restated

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
    assert hold(DISEASE, events)["readings redrawn"] == 1
    held = float(events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert 6.5 <= held <= 9.5


def test_a_haemoglobin_the_disease_allows_is_left_alone():
    events = [visit(1, [panel(1, ("Haemoglobin", "8.2 g/dL"))])]
    assert not hold(DISEASE, events)


def test_a_transfused_visit_is_allowed_the_higher_band_a_transfusion_produces():
    events = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))],
                    note="Two units of packed red cells transfused.")]
    hold(DISEASE, events)
    held = float(events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert 8.5 <= held <= 10.5


def test_a_haemoglobin_of_eleven_after_a_transfusion_is_left_alone():
    events = [visit(1, [panel(1, ("Haemoglobin", "11.0 g/dL"))],
                    note="Two units of packed red cells transfused.")]
    assert not hold(DISEASE, events)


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
    assert not hold(DISEASE, events)


# ---- what the visit said about the reading ---------------------------------------------------------


def test_a_later_reading_too_high_for_the_disease_is_redrawn_even_where_the_first_is_not():
    """The visit opens on a haemoglobin the disease allows and reports one it does not.

    Reading only the first of a visit's haemoglobins left a transfusion taking a patient from
    3.8 to 16.0 g/dL standing, because 3.8 is a figure the disease allows.
    """
    events = [visit(1, [panel(1, ("Haemoglobin", "3.8 g/dL")), panel(2, ("Haemoglobin", "16.0 g/dL"))],
                    note="Two units of packed red cells transfused.")]
    assert hold(DISEASE, events)["readings redrawn"] == 1
    opening, after = (float(p["metrics"][0]["observed_value"].split()[0])
                      for p in events[0]["lab_results"])
    assert opening == 3.8
    assert 8.5 <= after <= 10.5


def test_a_passage_quoting_the_reading_is_restated_with_it():
    """A note stating a haemoglobin its own report no longer holds contradicts the record."""
    events = [visit(1, [panel(1, ("Haemoglobin", "13.1 g/dL"))],
                    note="Full blood count shows a haemoglobin of 13.1 g/dL.")]
    hold(DISEASE, events)
    held = events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0]
    assert f"haemoglobin of {held} g/dL" in events[0]["note"]["note"]["assessment"]


def test_a_passage_and_its_report_spelling_one_reading_two_ways_still_agree():
    """A note states `12.0` where its own report holds `12`, so the figure is read by value."""
    events = [visit(1, [panel(1, ("Haemoglobin", "12 g/dL"))],
                    note="CBC shows mild anaemia (Hb 12.0 g/dL).")]
    hold(DISEASE, events)
    held = events[0]["lab_results"][0]["metrics"][0]["observed_value"].split()[0]
    assert f"(Hb {held} g/dL)" in events[0]["note"]["note"]["assessment"]


def test_a_figure_that_is_not_the_reading_is_left_where_it_stands():
    """The figures these reports hold are also a dosing interval and a cell count."""
    said = ("CBC shows mild anemia (Hb 12.0 g/dL). Urine microscopy: 12 white cells. "
            "Start IV ceftriaxone 2 g every 12 hours.")
    events = [visit(1, [panel(1, ("Haemoglobin", "12 g/dL"))], note=said)]
    hold(DISEASE, events)
    settled = events[0]["note"]["note"]["assessment"]
    assert "Urine microscopy: 12 white cells" in settled
    assert "ceftriaxone 2 g every 12 hours" in settled


def test_a_reading_no_longer_normal_stops_being_called_normal():
    said = "Repeat Full Blood Count (post-transfusion): Hb 16.0 g/dL (normal), WCC 24.0 x10^9/L."
    events = [visit(1, [panel(1, ("Haemoglobin", "16.0 g/dL"))],
                    note=said + " Two units of packed red cells transfused.")]
    hold(DISEASE, events)
    settled = events[0]["note"]["note"]["assessment"]
    assert "g/dL (low)" in settled
    assert "(normal)" not in settled


def test_another_analyte_called_normal_keeps_its_word():
    """The word has to sit immediately after the reading, or it belongs to something else."""
    restated = Restated(names=r"(?:ha?emoglobin|\bHb\b)", was=16.0, now="8.9")
    assert the_figure_restated("Hb 16.0 g/dL, WCC normal, platelets normal.", restated) == (
        "Hb 8.9 g/dL, WCC normal, platelets normal.")
