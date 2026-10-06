"""Holding a glycated haemoglobin to the rate it can actually move at."""

from typing import Any, Dict, List

from sampling.hold_the_hba1c_to_its_rate import (
    DAYS_PER_MONTH,
    MOVES_AT_MOST_PER_MONTH,
    THE_SAME_EPISODE_WITHIN_DAYS,
    believable_move,
    readings_of,
    settled,
)


def visit(offset: str, hba1c: float) -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "date_offset": offset,
                         "diagnoses": [{"name": "Type 2 diabetes mellitus"}]},
            "lab_results": [{"panel_name": "Glycaemic control", "metrics": [
                {"name": "HbA1c", "observed_value": f"{hba1c:g} %"}]}]}


def figures_of(encounters: List[Dict[str, Any]]) -> List[float]:
    return [float(str(metric["observed_value"]).split()[0])
            for encounter in encounters
            for panel in encounter["lab_results"] for metric in panel["metrics"]]


def test_a_jump_no_blood_could_make_in_a_month_is_brought_back() -> None:
    encounters = [visit("-2 months", 6.5), visit("-1 month", 12.0)]
    assert settled(encounters)
    older, newer = figures_of(encounters)
    assert abs(newer - older) <= believable_move(DAYS_PER_MONTH) + 0.05


def test_a_climb_spread_over_years_is_left_alone() -> None:
    """Six to fifteen over seventeen months is diabetes developing, not a bad reading."""
    encounters = [visit("-20 months", 6.0), visit("-3 months", 14.8)]
    assert settled(encounters) == []
    assert figures_of(encounters) == [6.0, 14.8]


def test_a_reading_that_already_agrees_with_its_neighbours_does_not_move() -> None:
    encounters = [visit("-12 months", 7.2), visit("-6 months", 7.6), visit("-1 month", 8.0)]
    assert settled(encounters) == []


def test_two_readings_in_the_same_week_may_differ_by_one_episode_of_allowance() -> None:
    allowed = believable_move(3.0)
    assert allowed == MOVES_AT_MOST_PER_MONTH * THE_SAME_EPISODE_WITHIN_DAYS / DAYS_PER_MONTH


def test_the_allowance_grows_with_the_gap() -> None:
    assert believable_move(DAYS_PER_MONTH * 6) > believable_move(DAYS_PER_MONTH)


def test_readings_come_back_oldest_first() -> None:
    encounters = [visit("-1 month", 8.0), visit("-12 months", 7.0)]
    assert [days for days, _ in readings_of(encounters)] == [360.0, 30.0]


def test_a_single_reading_has_nothing_to_disagree_with() -> None:
    encounters = [visit("-1 month", 15.0)]
    assert settled(encounters) == []
    assert figures_of(encounters) == [15.0]


def test_an_empty_record_settles_nothing() -> None:
    assert settled([]) == []


def test_a_visit_with_no_parseable_date_is_passed_over() -> None:
    encounters = [visit("", 6.0), visit("-1 month", 14.0)]
    assert readings_of(encounters) == [(30.0, encounters[1]["lab_results"][0]["metrics"][0])]
