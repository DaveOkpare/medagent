"""Holding a kidney that has failed for good on the level it sits at."""

import pytest

from sampling.hold_the_kidney_on_its_level import contradicts_in_kind, settle_the_rate_against_its_creatinine, hold, readings, the_failed_level


def visit(index: int, offset: str, creatinines: list[str], note: str = "", day: int = 1) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "setting": "Outpatient Clinic", "diagnoses": [{"name": note}]},
            "note": {"note": {"assessment": note}},
            "lab_results": [{"panel_name": "Electrolytes and Renal Function", "day": day,
                             "metrics": [{"name": "Creatinine", "observed_value": written}
                                         for written in creatinines]}]}


PATIENT = {"mrn_no": "PT1", "age": 54, "sex": "M"}
FAILED = "End-stage renal disease on haemodialysis"


# ---- which records are read -----------------------------------------------------------------------


def test_a_chronically_failed_kidney_is_found_with_the_level_it_sits_at():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["96 umol/L"])]
    when, level = the_failed_level(events)
    assert level == pytest.approx(486)


def test_an_acute_injury_is_not_a_kidney_that_has_failed_for_good():
    events = [visit(1, "-2 years", ["486 umol/L"], "Acute kidney injury, obstructive"),
              visit(2, "-1 year", ["96 umol/L"])]
    assert the_failed_level(events) is None
    assert hold(PATIENT, events) == 0


def test_discussing_dialysis_is_not_being_on_it():
    events = [visit(1, "-2 years", ["486 umol/L"], "CKD stage 4; dialysis was explained to him"),
              visit(2, "-1 year", ["96 umol/L"])]
    assert the_failed_level(events) is None


def test_a_transplant_does_bring_a_creatinine_back():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED),
              visit(2, "-1 year", ["96 umol/L"], "Renal transplant, functioning graft")]
    assert hold(PATIENT, events) == 0


# ---- lifting the later readings --------------------------------------------------------------------


def test_a_later_normal_creatinine_is_lifted_back_onto_the_level():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["96 umol/L"])]
    assert hold(PATIENT, events) == 1
    lifted = float(events[1]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert 486 * 0.8 <= lifted <= 486 * 1.1


def test_a_creatinine_already_in_failure_is_left_where_it_is():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["455 umol/L"])]
    assert hold(PATIENT, events) == 0


def test_a_falling_series_in_one_visit_keeps_its_fall():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED),
              visit(2, "-1 year", ["150 umol/L", "130 umol/L", "115 umol/L"])]
    hold(PATIENT, events)
    held = [float(m["observed_value"].split()[0]) for m in events[1]["lab_results"][0]["metrics"]]
    assert held[0] > held[1] > held[2]
    assert held[0] / held[2] == pytest.approx(150 / 115, rel=0.02)


def test_the_unit_the_report_used_is_the_unit_it_keeps():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["0.9 mg/dL"])]
    hold(PATIENT, events)
    assert events[1]["lab_results"][0]["metrics"][0]["observed_value"].endswith(" mg/dL")


def test_a_figure_with_no_unit_is_read_by_its_size():
    """A creatinine written bare as `1.9` can only be milligrams per decilitre."""
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["1.9"])]
    assert hold(PATIENT, events) == 1
    held = float(events[1]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    # Read as milligrams it is lifted to about five of them, not to five hundred of something else.
    assert 3.0 < held < 8.0


def test_a_creatinine_better_than_a_failed_kidney_allows_is_lifted_even_when_not_normal():
    """1.9 mg/dL reads as a filtration rate near 35, and stage 5 does not climb back to stage 3."""
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["200 umol/L"])]
    assert hold(PATIENT, events) == 1
    held = float(events[1]["lab_results"][0]["metrics"][0]["observed_value"].split()[0])
    assert held > 300


def test_a_creatinine_already_at_the_failed_level_is_left_alone():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["470 umol/L"])]
    assert hold(PATIENT, events) == 0


def test_the_filtration_rate_follows_the_creatinine_it_is_computed_from():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["96 umol/L"])]
    events[1]["lab_results"][0]["metrics"].append(
        {"name": "Estimated Glomerular Filtration Rate", "observed_value": "92 mL/min/1.73m2"})
    hold(PATIENT, events)
    rate = float(events[1]["lab_results"][0]["metrics"][-1]["observed_value"].split()[0])
    assert rate < 30


def test_holding_twice_changes_nothing_more():
    events = [visit(1, "-2 years", ["486 umol/L"], FAILED), visit(2, "-1 year", ["96 umol/L"])]
    hold(PATIENT, events)
    assert hold(PATIENT, events) == 0


# ---- the rate follows the creatinine it is arithmetic on ------------------------------------------


def with_a_rate(event: dict, rate: str) -> dict:
    """One visit whose panel also reports a filtration rate."""
    event["lab_results"][0]["metrics"].append(
        {"name": "Estimated Glomerular Filtration Rate", "observed_value": rate})
    return event


def rate_of(event: dict) -> float:
    return float(event["lab_results"][0]["metrics"][-1]["observed_value"].split()[0])


def test_a_failed_creatinine_beside_a_working_rate_contradicts_in_kind():
    assert contradicts_in_kind(486.0, 45.0)


def test_a_normal_creatinine_beside_a_failure_rate_contradicts_in_kind():
    assert contradicts_in_kind(82.0, 12.0)


def test_a_disagreement_an_equation_could_explain_is_left_alone():
    """Two equations differ by a third at the top of the range, which is not a contradiction."""
    assert not contradicts_in_kind(115.0, 50.0)
    assert not contradicts_in_kind(250.0, 35.0)


def test_a_normal_creatinine_beside_a_failure_rate_has_the_rate_recomputed():
    events = [with_a_rate(visit(1, "-1 year", ["82 umol/L"]), "12 mL/min/1.73m2")]
    assert settle_the_rate_against_its_creatinine(PATIENT, events) == 1
    assert rate_of(events[0]) > 60


def test_a_failed_creatinine_beside_a_working_rate_has_the_rate_recomputed():
    events = [with_a_rate(visit(1, "-1 year", ["486 umol/L"]), "45 mL/min/1.73m2")]
    assert settle_the_rate_against_its_creatinine(PATIENT, events) == 1
    assert rate_of(events[0]) < 30


def test_a_rate_that_already_follows_its_creatinine_is_left_alone():
    events = [with_a_rate(visit(1, "-1 year", ["486 umol/L"]), "11 mL/min/1.73m2")]
    assert settle_the_rate_against_its_creatinine(PATIENT, events) == 0
    assert rate_of(events[0]) == 11


def test_a_recomputed_rate_is_never_written_above_what_a_laboratory_reports():
    events = [with_a_rate(visit(1, "-1 year", ["50 umol/L"]), "12 mL/min/1.73m2")]
    settle_the_rate_against_its_creatinine(PATIENT, events)
    assert rate_of(events[0]) <= 120


def test_a_recomputed_rate_keeps_the_unit_the_report_used():
    events = [with_a_rate(visit(1, "-1 year", ["82 umol/L"]), "12 mL/min/1.73m2")]
    settle_the_rate_against_its_creatinine(PATIENT, events)
    assert events[0]["lab_results"][0]["metrics"][-1]["observed_value"].endswith("mL/min/1.73m2")


def test_a_panel_without_a_rate_has_nothing_to_settle():
    assert settle_the_rate_against_its_creatinine(PATIENT, [visit(1, "-1 year", ["82 umol/L"])]) == 0


def test_a_creatinine_in_milligrams_is_read_before_the_rate_is_judged():
    """5.4 mg/dL is 477 umol/L, a failed kidney, whatever rate the panel put beside it."""
    events = [with_a_rate(visit(1, "-1 year", ["5.4 mg/dL"]), "35 mL/min/1.73m2")]
    assert settle_the_rate_against_its_creatinine(PATIENT, events) == 1
    assert rate_of(events[0]) < 30
