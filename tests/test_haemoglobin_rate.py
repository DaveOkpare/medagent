"""Holding a haemoglobin to the rate a marrow can change it at."""

import re

from typing import Any, Dict, List, Optional

from sampling.hold_the_haemoglobin_to_its_rate import (
    HAEMATOCRIT_PER_HAEMOGLOBIN,
    MOVES_AT_MOST_PER_WEEK,
    VARIES_BETWEEN_TWO_DRAWS,
    believable_move,
    is_the_concentration,
    readings_of,
    says_what_happened,
    settled,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "F", "weight_kg": 61.0, "height_cm": 160.0}


def visit(offset: str, haemoglobin: float, note: str = "Routine review.",
          haematocrit: Optional[float] = None, drug: Optional[str] = None) -> Dict[str, Any]:
    metrics = [{"name": "Haemoglobin", "observed_value": f"{haemoglobin:g} g/dL"}]
    if haematocrit is not None:
        metrics.append({"name": "Haematocrit", "observed_value": f"{haematocrit:g} %"})
    return {"metadata": {"mrn_no": "PT1", "date_offset": offset, "diagnoses": [{"name": "Anaemia"}]},
            "note": {"note": {"objective": note}},
            "medications": [{"drug_name": drug}] if drug else [],
            "lab_results": [{"panel_name": "Full Blood Count", "metrics": metrics}]}


def figures(encounters: List[Dict[str, Any]]) -> List[float]:
    return [float(str(metric["observed_value"]).split()[0])
            for encounter in encounters for panel in encounter["lab_results"]
            for metric in panel["metrics"] if metric["name"] == "Haemoglobin"]


def test_a_rise_no_marrow_could_make_is_brought_back() -> None:
    encounters = [visit("-2 months", 4.4), visit("-1 month", 13.8)]
    assert settled(dict(PATIENT), encounters)
    older, newer = figures(encounters)
    assert abs(newer - older) <= believable_move(30.0) + 0.05


def test_a_rise_a_transfusion_explains_is_left_alone() -> None:
    encounters = [visit("-2 months", 4.4), visit("-1 month", 13.8, "Two units transfused.")]
    assert settled(dict(PATIENT), encounters) == []
    assert figures(encounters) == [4.4, 13.8]


def test_a_fall_a_haemorrhage_explains_is_left_alone() -> None:
    encounters = [visit("-2 months", 13.0), visit("-1 month", 4.0, "Massive haematemesis.")]
    assert settled(dict(PATIENT), encounters) == []


def test_a_transfusion_in_the_orders_counts_as_well_as_in_the_note() -> None:
    assert says_what_happened(visit("-1 month", 9.0, "Reviewed.", drug="packed red cells"))


def test_a_routine_visit_explains_nothing() -> None:
    assert not says_what_happened(visit("-1 month", 9.0))


def test_a_slow_climb_over_months_is_left_alone() -> None:
    encounters = [visit("-6 months", 7.0), visit("-1 month", 12.0)]
    assert settled(dict(PATIENT), encounters) == []


def test_two_draws_on_one_day_may_differ_by_laboratory_variation() -> None:
    assert believable_move(0.0) == VARIES_BETWEEN_TWO_DRAWS


def test_the_allowance_grows_a_gram_a_week_once_the_marrow_overtakes_the_laboratory() -> None:
    assert believable_move(7.0) == VARIES_BETWEEN_TWO_DRAWS
    assert believable_move(28.0) == MOVES_AT_MOST_PER_WEEK * 4
    assert believable_move(56.0) == MOVES_AT_MOST_PER_WEEK * 8


def test_a_month_of_marrow_is_not_a_month_plus_a_whole_draw_of_variation() -> None:
    """Summing the two allowed 6.5 g/dL in a month, which is how 13.4 became 19.9."""
    assert believable_move(29.0) < 6.0


def test_two_draws_on_one_day_that_cannot_both_be_true_are_settled() -> None:
    encounters = [visit("-1 month", 7.2), visit("-1 month", 14.6)]
    assert settled(dict(PATIENT), encounters)


def test_the_haematocrit_follows_the_haemoglobin_it_was_printed_beside() -> None:
    encounters = [visit("-2 months", 4.4, haematocrit=13.2), visit("-1 month", 13.8, haematocrit=41.4)]
    settled(dict(PATIENT), encounters)
    for encounter in encounters:
        metrics = {m["name"]: str(m["observed_value"]) for m in encounter["lab_results"][0]["metrics"]}
        haemoglobin = float(metrics["Haemoglobin"].split()[0])
        haematocrit = float(metrics["Haematocrit"].split()[0])
        assert abs(haematocrit - haemoglobin * HAEMATOCRIT_PER_HAEMOGLOBIN) < 0.2


def test_running_the_pass_over_its_own_output_changes_nothing_further() -> None:
    """Replacing "39" with "39.0" inside "39 %" and repeating it gave "39.0.0.0.0 %"."""
    encounters = [visit("-2 months", 4.4, haematocrit=13), visit("-1 month", 13.8, haematocrit=41)]
    settled(dict(PATIENT), encounters)
    once = [str(m["observed_value"]) for e in encounters for m in e["lab_results"][0]["metrics"]]
    for _ in range(3):
        settled(dict(PATIENT), encounters)
    twice = [str(m["observed_value"]) for e in encounters for m in e["lab_results"][0]["metrics"]]
    assert once == twice


def test_a_figure_keeps_its_unit_and_spacing_when_it_is_rewritten() -> None:
    encounters = [visit("-2 months", 4.4, haematocrit=13), visit("-1 month", 13.8, haematocrit=41)]
    settled(dict(PATIENT), encounters)
    for encounter in encounters:
        for metric in encounter["lab_results"][0]["metrics"]:
            written = str(metric["observed_value"])
            assert re.fullmatch(r"\d+(?:\.\d)? (?:g/dL|%)", written), written


def test_a_glycated_haemoglobin_is_not_the_concentration_in_the_blood() -> None:
    assert not is_the_concentration("HbA1c")
    assert not is_the_concentration("Haemoglobin electrophoresis")
    assert not is_the_concentration("Mean corpuscular haemoglobin")
    assert is_the_concentration("Haemoglobin")
    assert is_the_concentration("Hb")


def test_a_visit_with_no_readable_date_is_passed_over() -> None:
    assert readings_of([visit("", 9.0)]) == ([], [])


def test_an_empty_record_settles_nothing() -> None:
    assert settled(dict(PATIENT), []) == []


def test_a_single_reading_has_nothing_to_disagree_with() -> None:
    encounters = [visit("-1 month", 2.9)]
    assert settled(dict(PATIENT), encounters) == []
    assert figures(encounters) == [2.9]
