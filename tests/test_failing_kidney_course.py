"""Holding a chronic kidney disease to a course a kidney can take."""

from typing import Any, Dict, List, Optional

from sampling.hold_the_failing_kidney_to_its_course import Visit, held

PATIENT = {"mrn_no": "PT1", "age": 61, "sex": "M", "weight_kg": 70.0, "height_cm": 170.0}

CHRONIC = "Chronic kidney disease, stage 3b"
INJURED = "Acute kidney injury on chronic kidney disease"
ELSEWHERE = "Human immunodeficiency virus infection, on antiretroviral therapy"


def visit(index: int, offset: str, rate: Optional[float], diagnosis: str = CHRONIC) -> Dict[str, Any]:
    panels = [] if rate is None else [
        {"panel_name": "Renal function", "metrics": [
            {"name": "eGFR (CKD-EPI)", "observed_value": f"{rate:g} mL/min/1.73m2"},
            {"name": "Creatinine", "observed_value": "180 umol/L"}]}]
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"objective": f"Filtration rate {rate:g}." if rate else "Reviewed."}},
            "lab_results": panels}


def rates_of(encounters: List[Dict[str, Any]]) -> List[float]:
    return [float(str(metric["observed_value"]).split()[0])
            for encounter in encounters
            for panel in encounter["lab_results"]
            for metric in panel["metrics"] if metric["name"].startswith("eGFR")]


def test_a_kidney_that_climbs_back_is_brought_to_the_level_it_reached() -> None:
    encounters = [visit(0, "-24 months", 32.0), visit(1, "-12 months", 45.0)]
    assert held(dict(PATIENT), encounters) == 1
    assert rates_of(encounters) == [32.0, 32.0]


def test_a_kidney_that_keeps_failing_is_left_alone() -> None:
    encounters = [visit(0, "-24 months", 45.0), visit(1, "-12 months", 32.0)]
    assert held(dict(PATIENT), encounters) == 0
    assert rates_of(encounters) == [45.0, 32.0]


def test_an_injury_on_top_may_dip_below_the_level() -> None:
    encounters = [visit(0, "-24 months", 32.0), visit(1, "-12 months", 11.0, INJURED)]
    assert held(dict(PATIENT), encounters) == 0
    assert rates_of(encounters) == [32.0, 11.0]


def test_the_dip_an_injury_explains_does_not_become_the_new_level() -> None:
    encounters = [visit(0, "-24 months", 32.0), visit(1, "-12 months", 11.0, INJURED),
                  visit(2, "-6 months", 30.0)]
    assert held(dict(PATIENT), encounters) == 0
    assert rates_of(encounters) == [32.0, 11.0, 30.0]


def test_a_visit_coded_for_something_else_is_held_to_the_level_too() -> None:
    """A chronic kidney does not recover because the visit was coded for the HIV beside it."""
    encounters = [visit(0, "-24 months", 32.0), visit(1, "-12 months", 106.0, ELSEWHERE)]
    assert held(dict(PATIENT), encounters) == 1
    assert rates_of(encounters) == [32.0, 32.0]


def test_a_visit_coded_for_something_else_does_not_set_the_level() -> None:
    encounters = [visit(0, "-24 months", 55.0, ELSEWHERE), visit(1, "-12 months", 58.0, ELSEWHERE)]
    assert held(dict(PATIENT), encounters) == 0


def test_every_reading_in_a_ward_round_panel_is_corrected_not_just_the_first() -> None:
    encounters = [visit(0, "-24 months", 28.0)]
    encounters.append(visit(1, "-12 months", 40.0))
    encounters[1]["lab_results"][0]["metrics"].append(
        {"name": "Estimated Glomerular Filtration Rate", "observed_value": "40 mL/min/1.73m2"})
    assert held(dict(PATIENT), encounters) == 2
    assert rates_of(encounters) == [28.0, 28.0]


def test_a_filtration_above_the_failing_threshold_sets_no_level() -> None:
    encounters = [visit(0, "-24 months", 78.0), visit(1, "-12 months", 84.0)]
    assert held(dict(PATIENT), encounters) == 0


def test_a_record_with_no_filtration_anywhere_holds_nothing() -> None:
    assert held(dict(PATIENT), [visit(0, "-24 months", None)]) == 0


def test_an_empty_record_holds_nothing() -> None:
    assert held(dict(PATIENT), []) == 0


def test_only_a_chronic_visit_without_an_injury_sets_the_level() -> None:
    assert Visit(1.0, {}, [], chronic=True, injured=False).sets_the_level()
    assert not Visit(1.0, {}, [], chronic=True, injured=True).sets_the_level()
    assert not Visit(1.0, {}, [], chronic=False, injured=False).sets_the_level()


def test_an_injury_stops_explaining_a_kidney_that_has_already_failed_twice() -> None:
    injured = Visit(1.0, {}, [], chronic=True, injured=True)
    assert not injured.sets_the_level(has_failed_before=False)
    assert injured.sets_the_level(has_failed_before=True)


def test_a_visit_coded_for_something_else_never_sets_the_level() -> None:
    """However often the kidney has failed, a visit that does not code it is reporting in passing."""
    assert not Visit(1.0, {}, [], chronic=False, injured=False).sets_the_level(has_failed_before=True)


def test_a_kidney_that_fails_twice_cannot_return_to_normal_between() -> None:
    encounters = [visit(0, "-36 months", 7.0, INJURED), visit(1, "-24 months", 120.0),
                  visit(2, "-12 months", 7.0, INJURED), visit(3, "-6 months", 120.0)]
    assert held(dict(PATIENT), encounters) == 2
    assert max(rates_of(encounters)) <= 7.0
