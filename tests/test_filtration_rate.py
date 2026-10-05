"""Bringing a filtration rate no analyser could report back to the creatinine beside it."""

from data.derived_results import filtration_rate
from sampling.hold_the_kidney_on_its_level import THE_HIGHEST_RATE_REPORTED
from sampling.settle_the_filtration_rate import (
    beyond_what_a_report_states,
    settled,
    the_rate_for,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "M"}


def panel(*metrics) -> dict:
    return {"panel_name": "Electrolytes and Renal Function", "day": 1,
            "metrics": [{"name": name, "observed_value": written} for name, written in metrics]}


def visit(*panels) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": 1, "date_offset": "-7 months",
                         "diagnoses": [{"name": "Hypertension"}]},
            "note": {"note": {"assessment": "Reviewed."}}, "lab_results": list(panels)}


def rate_of(event: dict, index: int = -1) -> float:
    return float(event["lab_results"][0]["metrics"][index]["observed_value"].split()[0])


# ---- which rates no analyser could report --------------------------------------------------------


def test_a_rate_above_what_a_report_states_is_found():
    assert beyond_what_a_report_states({"observed_value": "10906 mL/min/1.73m2"})


def test_a_rate_a_report_could_state_is_left_alone():
    assert not beyond_what_a_report_states({"observed_value": "95 mL/min/1.73m2"})


def test_the_highest_figure_a_report_states_is_itself_allowed():
    assert not beyond_what_a_report_states(
        {"observed_value": f"{THE_HIGHEST_RATE_REPORTED:g} mL/min/1.73m2"})


def test_a_rate_one_above_it_is_not():
    assert beyond_what_a_report_states(
        {"observed_value": f"{THE_HIGHEST_RATE_REPORTED + 1:g} mL/min/1.73m2"})


# ---- what the creatinine beside it says ----------------------------------------------------------


def test_the_rate_is_taken_from_the_creatinine_in_its_own_panel():
    report = panel(("Creatinine", "0.4 mg/dL"), ("Estimated Glomerular Filtration Rate", "10906"))
    assert the_rate_for(report, PATIENT) == min(filtration_rate(0.4 * 88.4, 44, "M"),
                                                THE_HIGHEST_RATE_REPORTED)


def test_a_bare_creatinine_is_read_as_milligrams():
    """Read as micromoles, 0.4 describes a kidney filtering a hundred times faster than any kidney."""
    bare = panel(("Creatinine", "0.4"), ("Estimated Glomerular Filtration Rate", "10906"))
    written = panel(("Creatinine", "0.4 mg/dL"), ("Estimated Glomerular Filtration Rate", "10906"))
    assert the_rate_for(bare, PATIENT) == the_rate_for(written, PATIENT)


def test_a_panel_stating_no_creatinine_falls_back_to_the_highest_a_report_states():
    report = panel(("Estimated Glomerular Filtration Rate", "7790"))
    assert the_rate_for(report, PATIENT) == THE_HIGHEST_RATE_REPORTED


def test_the_rate_is_never_computed_above_what_a_report_states():
    report = panel(("Creatinine", "0.1 mg/dL"), ("Estimated Glomerular Filtration Rate", "9089"))
    assert the_rate_for(report, PATIENT) <= THE_HIGHEST_RATE_REPORTED


# ---- settling a record ---------------------------------------------------------------------------


def test_an_impossible_rate_is_recomputed():
    event = visit(panel(("Creatinine", "0.4 mg/dL"),
                        ("Estimated Glomerular Filtration Rate", "10906 mL/min/1.73m2")))
    assert settled(PATIENT, [event])
    assert rate_of(event) <= THE_HIGHEST_RATE_REPORTED


def test_a_possible_rate_is_left_exactly_as_it_reads():
    event = visit(panel(("Creatinine", "96 umol/L"),
                        ("Estimated Glomerular Filtration Rate", "85 mL/min/1.73m2")))
    assert settled(PATIENT, [event]) == []
    assert rate_of(event) == 85


def test_the_unit_the_report_used_is_the_unit_it_keeps():
    event = visit(panel(("Creatinine", "0.4 mg/dL"),
                        ("Estimated Glomerular Filtration Rate", "10906 mL/min/1.73m2")))
    settled(PATIENT, [event])
    assert event["lab_results"][0]["metrics"][-1]["observed_value"].endswith("mL/min/1.73m2")


def test_settling_twice_changes_nothing_more():
    event = visit(panel(("Creatinine", "0.4 mg/dL"),
                        ("Estimated Glomerular Filtration Rate", "10906 mL/min/1.73m2")))
    settled(PATIENT, [event])
    once = rate_of(event)
    assert settled(PATIENT, [event]) == []
    assert rate_of(event) == once


def test_a_visit_reporting_no_rate_is_left_alone():
    event = visit(panel(("Creatinine", "96 umol/L")))
    assert settled(PATIENT, [event]) == []
