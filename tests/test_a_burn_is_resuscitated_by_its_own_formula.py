"""Every major burn carries the fluid its own note's formula asks for.

Covers `let_a_burn_be_resuscitated_by_its_own_formula`. Twenty-three visits code a burn at Severe or
Life Threatening with a stated burnt area, every one names the Parkland formula in its note or in
the duration field of the order itself, and twenty-one of them ordered less than the modified
Brooke coefficient of 2 mL/kg/%TBSA -- four of them less than one. PT000205 weighs 96 kg with 30 %
burnt, so the formula asks for 11,520 mL and the record ordered a litre every eight hours.

The two left alone are inside the accepted band, which is a clinical choice and not an error. The
first day of the fluid chart follows the order because Parkland governs the first twenty-four
hours; days two onward are a taper the formula says nothing about, and the tests here hold that
boundary as deliberately as they hold the repair.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_a_burn_be_resuscitated_by_its_own_formula import (
    A_COEFFICIENT_WORTH_LEAVING, COHORT_FILES, DATA_DIR, PARKLAND, THE_FIRST_DAY, APhase,
    it_is_a_major_burn, it_is_already_in_the_band, settled, the_burnt_area,
    the_crystalloid_orders, the_first_days_balance_recomputed, the_formula_asks_for,
    the_phases_of, the_volume_ordered, the_window_of)

THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
A_MAJOR_BURN_IN_THE_CORPUS = 23
A_CHART_WORTH_TRUSTING = 1900
CLOSE_ENOUGH = 0.02


def every_major_burn():
    """Each visit in the corpus coding a burn grave enough for formula-led resuscitation."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, encounters in charts.items():
            for encounter in encounters:
                if it_is_a_major_burn(encounter):
                    yield mrn, encounter


def test_the_audit_reads_the_charts_rather_than_finding_none() -> None:
    assert sum(len(charts) for charts in THE_CHARTS.values()) >= A_CHART_WORTH_TRUSTING


def test_the_corpus_holds_the_burns_the_pass_reasoned_about() -> None:
    """A burn appearing or leaving changes what the docstring counted."""
    stated = [one for _, one in every_major_burn()
              if the_burnt_area(one) and (one.get("vitals") or {}).get("weight_kg")]
    assert len(stated) == A_MAJOR_BURN_IN_THE_CORPUS


def test_no_major_burn_is_resuscitated_below_the_accepted_band() -> None:
    adrift = []
    for mrn, encounter in every_major_burn():
        burnt = the_burnt_area(encounter)
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        if not burnt or not weight:
            continue
        if not it_is_already_in_the_band(encounter, weight, burnt):
            adrift.append(f"{mrn} E{encounter['metadata'].get('event_index')}")
    assert adrift == [], adrift


def test_every_repaired_burn_carries_the_formula_its_record_names() -> None:
    """Of the twenty-three, the ones the pass wrote hold Parkland to within rounding."""
    for mrn, encounter in every_major_burn():
        burnt = the_burnt_area(encounter)
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        orders = the_crystalloid_orders(encounter)
        if not burnt or not weight or len(orders) != 2:
            continue
        wanted = the_formula_asks_for(weight, burnt)
        assert abs(sum(one["dosage"] for one in orders) - wanted) <= wanted * CLOSE_ENOUGH, mrn


def test_the_first_day_of_the_chart_holds_what_the_order_runs() -> None:
    for mrn, encounter in every_major_burn():
        orders = the_crystalloid_orders(encounter)
        rows = [one for one in encounter.get("fluid_balance") or ()
                if one.get("day") == THE_FIRST_DAY]
        if len(orders) != 2 or not rows:
            continue
        assert rows[0]["intravenous_intake_ml"] == round(sum(one["dosage"] for one in orders)), mrn


def test_every_first_day_balance_is_the_arithmetic_of_its_own_columns() -> None:
    for mrn, encounter in every_major_burn():
        for row in encounter.get("fluid_balance") or ():
            if row.get("day") != THE_FIRST_DAY:
                continue
            assert row["balance_ml"] == ((row.get("oral_intake_ml") or 0)
                                         + (row.get("intravenous_intake_ml") or 0)
                                         - (row.get("urine_output_ml") or 0)
                                         - (row.get("other_losses_ml") or 0)), mrn


def a_burn(tbsa: str = "30 % TBSA", severity: str = "Life Threatening",
           weight: float = 70.0) -> dict:
    """One major burn with a litre every eight hours against it."""
    return {"metadata": {"event_index": 1, "severity": severity,
                         "diagnoses": [{"name": f"Major burns ({tbsa})"}]},
            "vitals": {"weight_kg": weight},
            "note": {"note": {"daily_notes": "Ringer's lactate 1000 mL q8h (Parkland-guided)."}},
            "medications": [{"drug_name": "Ringer's lactate", "dosage": 1000.0,
                             "dosage_unit": "mL", "frequency": "every 8 hours",
                             "duration": "Parkland formula for 24 hours"}],
            "fluid_balance": [{"day": 1, "oral_intake_ml": 150, "intravenous_intake_ml": 3000,
                               "urine_output_ml": 800, "other_losses_ml": 100,
                               "balance_ml": 2250}]}


def test_the_formula_is_four_millilitres_a_kilogram_a_per_cent() -> None:
    assert the_formula_asks_for(70.0, 30.0) == 8400.0
    assert PARKLAND == 4.0


def test_half_the_volume_runs_in_the_first_eight_hours() -> None:
    first, second = the_phases_of(8400.0)
    assert (first.millilitres, second.millilitres) == (4200, 4200.0)
    assert first.window == "over the first 8 hours"
    assert second.window == "over the next 16 hours"


def test_an_odd_volume_puts_its_remainder_in_the_second_phase() -> None:
    first, second = the_phases_of(6925.0)
    assert first.millilitres + second.millilitres == 6925.0


def test_a_phase_states_the_formula_in_its_duration() -> None:
    assert APhase(4200, "over the first 8 hours").duration == (
        "over the first 8 hours (Parkland formula)")


def test_the_window_of_an_order_drops_the_formula_name() -> None:
    assert the_window_of({"duration": "over the first 8 hours (Parkland formula)"}) == (
        "over the first 8 hours")


def test_an_order_naming_no_formula_has_no_window() -> None:
    assert the_window_of({"duration": "5 days"}) == ""


def test_a_mild_burn_is_not_this_pass_concern() -> None:
    assert it_is_a_major_burn(a_burn(severity="Mild")) is False


def test_a_grave_illness_that_is_not_a_burn_is_not_either() -> None:
    encounter = a_burn()
    encounter["metadata"]["diagnoses"] = [{"name": "Severe malaria"}]
    assert it_is_a_major_burn(encounter) is False


def test_the_burnt_area_is_read_from_the_diagnosis_or_the_note() -> None:
    assert the_burnt_area(a_burn()) == 30.0
    bare = a_burn(tbsa="mixed thickness")
    bare["note"]["note"]["daily_notes"] = "Burns to 18% total body surface area."
    assert the_burnt_area(bare) == 18.0


def test_a_burn_stating_no_area_is_left_for_a_reading_by_hand() -> None:
    bare = a_burn(tbsa="mixed thickness")
    assert the_burnt_area(bare) is None
    assert settled({}, [bare]) == {"a major burn stating no area or weight, left alone": 1}


def test_what_an_order_delivers_in_a_day_counts_its_schedule() -> None:
    assert the_volume_ordered(a_burn()) == 3000.0


def test_a_burn_inside_the_band_is_left_as_it_is() -> None:
    inside = a_burn()
    inside["medications"][0]["dosage"] = 2000.0
    assert the_volume_ordered(inside) / (70.0 * 30.0) >= A_COEFFICIENT_WORTH_LEAVING
    assert it_is_already_in_the_band(inside, 70.0, 30.0) is True


def test_a_burn_below_the_band_is_not() -> None:
    assert it_is_already_in_the_band(a_burn(), 70.0, 30.0) is False


def test_one_burn_is_settled_in_place() -> None:
    patient = {"mrn_no": "PT000001",
               "expected_event_timeline": [{"event_index": 1, "key_highlights": {
                   "medication_highlights": ["Ringer's lactate 1000 mL every 8 hours"]}}]}
    encounter = a_burn()
    report = settled(patient, [encounter])
    assert report["an order written to the formula the record names"] == 2
    assert [one["dosage"] for one in the_crystalloid_orders(encounter)] == [4200.0, 4200.0]
    assert encounter["fluid_balance"][0]["intravenous_intake_ml"] == 8400
    assert encounter["fluid_balance"][0]["balance_ml"] == 7650
    assert patient["expected_event_timeline"][0]["key_highlights"]["medication_highlights"] == [
        "Ringer's lactate 4200 mL continuous infusion over the first 8 hours",
        "Ringer's lactate 4200 mL continuous infusion over the next 16 hours"]


def test_the_prose_follows_the_volume_that_moved() -> None:
    encounter = a_burn()
    settled({}, [encounter])
    assert encounter["note"]["note"]["daily_notes"] == (
        "Ringer's lactate 4200 mL over the first 8 hours then 4200 mL over the next 16 hours "
        "(Parkland-guided).")


def test_the_two_phases_are_told_apart_by_their_window() -> None:
    """Both carry the same volume, so a highlight without the window would read twice the same."""
    first, second = the_phases_of(8400.0)
    assert first.window != second.window


def test_only_the_first_day_of_the_chart_follows_the_order() -> None:
    encounter = a_burn()
    encounter["fluid_balance"].append({"day": 2, "oral_intake_ml": 200,
                                       "intravenous_intake_ml": 3000, "urine_output_ml": 950,
                                       "other_losses_ml": 120, "balance_ml": 2130})
    assert the_first_days_balance_recomputed(encounter, 8400.0) == 1
    assert encounter["fluid_balance"][1]["intravenous_intake_ml"] == 3000


def test_a_chart_already_following_the_order_moves_nothing() -> None:
    encounter = a_burn()
    the_first_days_balance_recomputed(encounter, 8400.0)
    assert the_first_days_balance_recomputed(encounter, 8400.0) == 0


def test_a_visit_with_no_chart_is_settled_without_one() -> None:
    encounter = a_burn()
    del encounter["fluid_balance"]
    assert the_first_days_balance_recomputed(encounter, 8400.0) == 0
    assert settled({}, [encounter])["an order written to the formula the record names"] == 2
