"""Holding a haemoglobin to the rate a marrow can change it at."""

import re

from collections import Counter
from typing import Any, Dict, List, Optional

from sampling.hold_the_haemoglobin_to_its_rate import (
    AS_A_REPORT_STATES_IT,
    HAEMATOCRIT_PER_HAEMOGLOBIN,
    MOVES_AT_MOST_PER_WEEK,
    VARIES_BETWEEN_TWO_DRAWS,
    believable_move,
    concentrations_in,
    is_the_concentration,
    the_unit_put_right,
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
    assert settled(dict(PATIENT), encounters, Counter())
    older, newer = figures(encounters)
    assert abs(newer - older) <= believable_move(30.0) + 0.05


def test_a_rise_a_transfusion_explains_is_left_alone() -> None:
    encounters = [visit("-2 months", 4.4), visit("-1 month", 13.8, "Two units transfused.")]
    assert settled(dict(PATIENT), encounters, Counter()) == []
    assert figures(encounters) == [4.4, 13.8]


def test_a_fall_a_haemorrhage_explains_is_left_alone() -> None:
    encounters = [visit("-2 months", 13.0), visit("-1 month", 4.0, "Massive haematemesis.")]
    assert settled(dict(PATIENT), encounters, Counter()) == []


def test_a_transfusion_in_the_orders_counts_as_well_as_in_the_note() -> None:
    assert says_what_happened(visit("-1 month", 9.0, "Reviewed.", drug="packed red cells"))


def test_a_routine_visit_explains_nothing() -> None:
    assert not says_what_happened(visit("-1 month", 9.0))


def test_a_slow_climb_over_months_is_left_alone() -> None:
    encounters = [visit("-6 months", 7.0), visit("-1 month", 12.0)]
    assert settled(dict(PATIENT), encounters, Counter()) == []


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
    assert settled(dict(PATIENT), encounters, Counter())


def test_the_haematocrit_follows_the_haemoglobin_it_was_printed_beside() -> None:
    encounters = [visit("-2 months", 4.4, haematocrit=13.2), visit("-1 month", 13.8, haematocrit=41.4)]
    settled(dict(PATIENT), encounters, Counter())
    for encounter in encounters:
        metrics = {m["name"]: str(m["observed_value"]) for m in encounter["lab_results"][0]["metrics"]}
        haemoglobin = float(metrics["Haemoglobin"].split()[0])
        haematocrit = float(metrics["Haematocrit"].split()[0])
        assert abs(haematocrit - haemoglobin * HAEMATOCRIT_PER_HAEMOGLOBIN) < 0.2


def test_running_the_pass_over_its_own_output_changes_nothing_further() -> None:
    """Replacing "39" with "39.0" inside "39 %" and repeating it gave "39.0.0.0.0 %"."""
    encounters = [visit("-2 months", 4.4, haematocrit=13), visit("-1 month", 13.8, haematocrit=41)]
    settled(dict(PATIENT), encounters, Counter())
    once = [str(m["observed_value"]) for e in encounters for m in e["lab_results"][0]["metrics"]]
    for _ in range(3):
        settled(dict(PATIENT), encounters, Counter())
    twice = [str(m["observed_value"]) for e in encounters for m in e["lab_results"][0]["metrics"]]
    assert once == twice


def test_a_figure_keeps_its_unit_and_spacing_when_it_is_rewritten() -> None:
    encounters = [visit("-2 months", 4.4, haematocrit=13), visit("-1 month", 13.8, haematocrit=41)]
    settled(dict(PATIENT), encounters, Counter())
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
    assert settled(dict(PATIENT), [], Counter()) == []


def test_a_single_reading_has_nothing_to_disagree_with() -> None:
    encounters = [visit("-1 month", 2.9)]
    assert settled(dict(PATIENT), encounters, Counter()) == []
    assert figures(encounters) == [2.9]


# ---- the unit a reading is stated in -------------------------------------------------------------


def test_a_decilitre_figure_labelled_grams_per_litre_is_relabelled() -> None:
    """18.3 g/L is a tenth of any haemoglobin a living patient has, so the label is what is wrong.
    Read by a pass that takes only the leading figure, it was compared against a scale it was
    never in."""
    metric = {"name": "Haemoglobin", "observed_value": "18.3 g/L"}
    assert the_unit_put_right(metric)
    assert metric["observed_value"] == f"18.3 {AS_A_REPORT_STATES_IT}"


def test_a_reading_with_no_unit_is_given_one() -> None:
    metric = {"name": "Haemoglobin", "observed_value": "13"}
    assert the_unit_put_right(metric)
    assert metric["observed_value"] == f"13 {AS_A_REPORT_STATES_IT}"


def test_a_reading_already_stated_properly_is_left_exactly_as_it_is() -> None:
    metric = {"name": "Haemoglobin", "observed_value": "11.4 g/dL"}
    assert not the_unit_put_right(metric)
    assert metric["observed_value"] == "11.4 g/dL"


def test_a_note_on_the_unit_is_not_mistaken_for_the_wrong_unit() -> None:
    metric = {"name": "Haemoglobin", "observed_value": "12.0 g/dL (patient's own baseline)"}
    assert not the_unit_put_right(metric)


def test_a_figure_outside_the_decilitre_scale_is_not_relabelled() -> None:
    """A genuine grams-per-litre reading is a different number, not a different label."""
    metric = {"name": "Haemoglobin", "observed_value": "134 g/L"}
    assert not the_unit_put_right(metric)
    assert metric["observed_value"] == "134 g/L"


def test_a_reading_with_no_figure_at_all_is_passed_over() -> None:
    assert not the_unit_put_right({"name": "Haemoglobin", "observed_value": "pending"})


def test_every_concentration_in_a_record_is_found_whatever_its_panel() -> None:
    encounters = [visit("-1 month", 9.0, haematocrit=27.0), visit("-2 weeks", 9.4)]
    assert len(list(concentrations_in(encounters))) == 2


# ---- what the record has already explained ------------------------------------------------------


def test_a_visit_recording_no_bleeding_is_not_a_visit_recording_a_bleed() -> None:
    """"No melaena, no haematemesis, no bleeding" is how every history is taken. Counted as an
    explanation it licensed every jump in the corpus and this sweep held nothing at all."""
    assert not says_what_happened(
        visit("-1 month", 9.0, "No melaena, no haematemesis, no bleeding."))
    assert not says_what_happened(visit("-1 month", 9.0, "CT head shows no haemorrhage."))
    assert not says_what_happened(
        visit("-1 month", 9.0, "Held for anaemia, with no sign of ongoing bleeding."))


def test_a_bleed_the_record_states_still_explains_a_jump() -> None:
    assert says_what_happened(visit("-1 month", 9.0, "Bleeding peptic ulcer, melaena for two days."))


def test_a_jump_a_denied_bleed_cannot_explain_is_brought_back() -> None:
    """Which of the two readings moves is the sweep's own business; that they end up within a
    month of each other is the invariant."""
    encounters = [visit("-2 months", 4.4), visit("-1 month", 13.8, "No bleeding, no melaena.")]
    assert settled(dict(PATIENT), encounters, Counter())
    was, now = figures(encounters)
    assert abs(now - was) <= believable_move(30.44)


# ---- carrying the move into what quoted it ---------------------------------------------------------

# A pair a marrow cannot get across, where the older reading is the one brought towards the newer.
TOO_FAR_APART = (4.4, 13.8)


def test_a_passage_quoting_the_reading_is_restated_with_it() -> None:
    """A note stating a haemoglobin its own report no longer holds contradicts the record."""
    older, newer = TOO_FAR_APART
    said = f"Full blood count shows haemoglobin {older:g} g/dL (low), reticulocytes 1.1 %."
    encounters = [visit("-2 months", older, said), visit("-1 month", newer)]
    tally: Counter = Counter()
    assert settled(dict(PATIENT), encounters, tally)
    assert tally["passages restated to the reading now reported"] == 1
    held = str(encounters[0]["lab_results"][0]["metrics"][0]["observed_value"]).split()[0]
    assert float(held) != older
    assert f"haemoglobin {held} g/dL (low)" in encounters[0]["note"]["note"]["objective"]


def test_a_passage_and_its_report_spelling_one_reading_two_ways_still_agree() -> None:
    """A note states `4.40` where its own report holds `4.4`, so the figure is read by value."""
    older, newer = TOO_FAR_APART
    encounters = [visit("-2 months", older, f"Hb {older:.2f} g/dL on arrival."),
                  visit("-1 month", newer)]
    settled(dict(PATIENT), encounters, Counter())
    held = str(encounters[0]["lab_results"][0]["metrics"][0]["observed_value"]).split()[0]
    assert f"Hb {held} g/dL" in encounters[0]["note"]["note"]["objective"]


def test_another_measurement_written_in_the_same_unit_is_left_where_it_stands() -> None:
    """Twelve measurements in this corpus are written in g/dL, the cell concentration among them.

    A figure is this reading only where the passage names it, so restating the haemoglobin leaves a
    mean cell haemoglobin concentration written as the same figure beside it alone. The two are
    given one figure here because that is the case a unit alone cannot tell apart.
    """
    older, newer = TOO_FAR_APART
    said = (f"Haemoglobin {older:g} g/dL, mean cell haemoglobin concentration {older:g} g/dL.")
    encounters = [visit("-2 months", older, said), visit("-1 month", newer)]
    settled(dict(PATIENT), encounters, Counter())
    held = str(encounters[0]["lab_results"][0]["metrics"][0]["observed_value"]).split()[0]
    settled_note = encounters[0]["note"]["note"]["objective"]
    assert f"mean cell haemoglobin concentration {older:g} g/dL" in settled_note
    assert f"Haemoglobin {held} g/dL," in settled_note


def test_a_reading_that_did_not_move_restates_nothing() -> None:
    encounters = [visit("-2 months", 8.0, "Haemoglobin 8.0 g/dL, unchanged.")]
    tally: Counter = Counter()
    settled(dict(PATIENT), encounters, tally)
    assert not tally["passages restated to the reading now reported"]
    assert "Haemoglobin 8.0 g/dL" in encounters[0]["note"]["note"]["objective"]
