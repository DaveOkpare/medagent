"""Settling a haemoglobin that every other figure in its own blood count contradicts."""

from sampling.settle_the_haemoglobin_against_its_indices import (
    contradicts_its_indices,
    determined_haemoglobin,
    settled_in,
    the_haemoglobin_in,
)


def metric(name: str, written: str) -> dict:
    return {"name": name, "observed_value": written, "is_abnormal": True}


def count(haemoglobin: str, haematocrit: str, cells: str, cell_haemoglobin: str,
          concentration: str) -> dict:
    """One full blood count, written as the corpus writes it."""
    return {"panel_name": "Full Blood Count", "day": 1,
            "metrics": [metric("Haemoglobin", haemoglobin),
                        metric("Haematocrit", haematocrit),
                        metric("Red Blood Cell Count", cells),
                        metric("Mean Cell Haemoglobin", cell_haemoglobin),
                        metric("Mean Cell Haemoglobin Concentration", concentration)]}


def visit(*panels) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": 2, "date_offset": "-3 months",
                         "diagnoses": [{"name": "Iron deficiency anaemia"}]},
            "note": {"note": {"assessment": "Reviewed."}}, "lab_results": list(panels)}


def figure(panel: dict) -> float:
    return float(the_haemoglobin_in(panel)["observed_value"].split()[0])


# ---- what the indices determine -------------------------------------------------------------------


def test_the_two_indices_determine_the_haemoglobin_they_agree_on():
    """33.3 against a haematocrit of 28.2, and 26.9 pg against 3.5 cells, both give 9.4 g/dL."""
    panel = count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL")
    assert round(determined_haemoglobin(panel), 1) == 9.4


def test_a_panel_whose_indices_disagree_determines_nothing():
    panel = count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "40.0 pg", "33.3 g/dL")
    assert determined_haemoglobin(panel) is None


def test_a_panel_without_a_concentration_determines_nothing():
    panel = {"panel_name": "Admission Screen", "day": 1,
             "metrics": [metric("Haemoglobin", "16.8 g/dL"), metric("Sodium", "136 mmol/L")]}
    assert determined_haemoglobin(panel) is None


def test_a_haematocrit_written_as_a_fraction_determines_nothing():
    """The panel's arithmetic is in percentages; 0.28 is the same figure in another form."""
    panel = count("16.8 g/dL", "0.28", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL")
    assert determined_haemoglobin(panel) is None


def test_a_concentration_written_per_litre_is_read_as_the_same_figure():
    panel = count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "333 g/L")
    assert round(determined_haemoglobin(panel), 1) == 9.4


# ---- which panels contradict themselves -----------------------------------------------------------


def test_a_panel_denying_its_own_haemoglobin_is_found():
    assert contradicts_its_indices(count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))


def test_a_panel_that_agrees_with_itself_is_left_alone():
    """Haemoglobin 9.4 with haematocrit 28.2 is the same blood described twice."""
    assert not contradicts_its_indices(count("9.4 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg",
                                             "33.3 g/dL"))


def test_rounding_is_not_a_contradiction():
    panel = count("9.6 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL")
    assert not contradicts_its_indices(panel)


# ---- settling the visit ---------------------------------------------------------------------------


def test_the_haemoglobin_is_written_as_its_indices_determine_it():
    event = visit(count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))
    assert len(settled_in(event)) == 1
    assert figure(event["lab_results"][0]) == 9.4


def test_nothing_else_in_the_panel_moves():
    """The indices were already right; it was the haemoglobin that had drifted from them."""
    event = visit(count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))
    settled_in(event)
    rest = [m["observed_value"] for m in event["lab_results"][0]["metrics"][1:]]
    assert rest == ["28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"]


def test_a_trend_across_the_visit_is_kept():
    event = visit(count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"),
                  count("16.9 g/dL", "28.5 %", "3.6 x10^12/L", "26.4 pg", "33.3 g/dL"),
                  count("17 g/dL", "28.8 %", "3.7 x10^12/L", "25.9 pg", "33.3 g/dL"))
    settled_in(event)
    settled = [figure(panel) for panel in event["lab_results"]]
    assert settled == sorted(settled)
    assert settled[0] < settled[-1]


def test_the_same_figure_repeated_without_indices_is_settled_too():
    """An admission screen quoting the blood count beside it carries no indices of its own."""
    screen = {"panel_name": "Admission Screen", "day": 1,
              "metrics": [metric("Haemoglobin", "16.8 g/dL"), metric("Sodium", "136 mmol/L")]}
    event = visit(screen, count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))
    assert len(settled_in(event)) == 2
    assert figure(screen) == 9.4


def test_a_different_figure_repeated_without_indices_is_left_alone():
    screen = {"panel_name": "Admission Screen", "day": 1,
              "metrics": [metric("Haemoglobin", "12.1 g/dL")]}
    event = visit(screen, count("16.8 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))
    settled_in(event)
    assert figure(screen) == 12.1


def test_a_haemoglobin_written_per_litre_is_settled_in_that_unit():
    event = visit(count("168 g/L", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))
    settled_in(event)
    written = the_haemoglobin_in(event["lab_results"][0])["observed_value"]
    assert written.endswith("g/L")
    assert figure(event["lab_results"][0]) == 94


def test_a_visit_whose_counts_agree_is_left_alone():
    event = visit(count("9.4 g/dL", "28.2 %", "3.5 x10^12/L", "26.9 pg", "33.3 g/dL"))
    assert settled_in(event) == []


def test_a_visit_reporting_no_blood_count_is_left_alone():
    event = visit({"panel_name": "Urinalysis", "day": 1,
                   "metrics": [metric("Protein", "Negative")]})
    assert settled_in(event) == []
