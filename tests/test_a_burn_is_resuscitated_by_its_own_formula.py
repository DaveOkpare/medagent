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

The formula's clock runs from the injury, so the other boundary is how old the burn is. Three of
the twenty-four date it past the window: two are refuted by their own arrival physiology and have
the dating clause moved, and EV000071's is corroborated, so the formula's name comes out of it
instead. The interval is read only from a clause that names the injury -- EV000071 dates an
unrelated dermatitis fourteen months back -- and a range is read at its later end.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_a_burn_be_resuscitated_by_its_own_formula import (
    as_the_report_reads,
    AN_ORDER_NO_LONGER_CLAIMING_IT, AS_A_REWRITE_IS_REPORTED, AS_THE_BURN_IS_DATED,
    AS_THE_FORMULA_IS_UNCLAIMED, A_COEFFICIENT_WORTH_LEAVING, COHORT_FILES, DATA_DIR, PARKLAND,
    THE_FIRST_DAY, THE_FORMULA_GOVERNS_THE_FIRST_HOURS, THE_FORMULA_NAMED, APhase,
    it_is_a_major_burn, it_is_already_in_the_band, settled, the_burnt_area,
    the_crystalloid_orders, the_first_days_balance_recomputed, the_formula_asks_for,
    the_formula_still_governs, the_hours_since_the_injury, the_phases_of, the_prose_of,
    the_volume_ordered, the_window_of)

THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
A_MAJOR_BURN_IN_THE_CORPUS = 23
# Of the twenty-four the diagnoses and severities name, three date the injury past the window the
# formula prescribes for.
A_BURN_THE_FORMULA_NO_LONGER_GOVERNS = 1
# Two arrive six hours after the injury, and the two re-dated clauses now read the same way.
A_BURN_DATED_AT_ALL = 5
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


def every_burn_of(mrn: str):
    """Each visit of one record that codes a burn grave enough for this pass."""
    for charts in THE_CHARTS.values():
        for one in charts.get(mrn) or ():
            if it_is_a_major_burn(one):
                yield one


def the_visit(mrn: str, index: int) -> dict:
    """One visit of one record, by the index it carries."""
    return next(one for one in every_burn_of(mrn)
                if one["metadata"].get("event_index") == index)


def test_the_window_is_the_twenty_four_hours_the_formula_prescribes_for() -> None:
    assert THE_FORMULA_GOVERNS_THE_FIRST_HOURS == 24.0


def test_a_burn_the_record_does_not_date_is_taken_as_this_visit() -> None:
    """Most burns date nothing, and a missing interval must not read as a late one."""
    assert the_hours_since_the_injury(a_burn()) is None
    assert the_formula_still_governs(a_burn()) is True


def test_an_interval_is_read_in_the_unit_it_is_written_in() -> None:
    for written, hours in (("6 hours ago", 6.0), ("2 days earlier", 48.0),
                           ("3 weeks previously", 504.0), ("two days previously", 48.0),
                           ("06 h post-injury", 6.0)):
        encounter = a_burn()
        encounter["note"]["note"]["daily_notes"] = f"Scald burn sustained {written}."
        assert the_hours_since_the_injury(encounter) == hours, written


def test_a_range_is_read_at_its_later_end() -> None:
    """The reading that keeps the formula off a burn that may be the older of the two."""
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = "Burns sustained 2\u20113 months ago."
    assert the_hours_since_the_injury(encounter) == 3 * 730.5


def test_the_furthest_interval_stated_is_the_one_read() -> None:
    """A detector that chose the nearest would let one stray day-one line admit a late burn."""
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = (
        "Day 1 (06 h post-injury): arrived. Scald burn sustained 7 days earlier.")
    assert the_hours_since_the_injury(encounter) == 168.0


def test_an_interval_in_a_clause_naming_no_injury_dates_nothing() -> None:
    """EV000071 dates an unrelated dermatitis fourteen months back in a clause of its own."""
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = (
        "Burns to the trunk. A similar dermatitis was seen in clinic 14 months ago.")
    assert the_hours_since_the_injury(encounter) is None


def test_a_burn_inside_the_window_is_still_the_formula_s() -> None:
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = "Arrived 6 h post-injury with 30 % TBSA burns."
    assert the_formula_still_governs(encounter) is True


def test_a_burn_at_the_edge_of_the_window_is_still_the_formula_s() -> None:
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = "Burn sustained 24 hours earlier."
    assert the_formula_still_governs(encounter) is True


def test_a_burn_past_the_window_is_not() -> None:
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = "Burn sustained 25 hours earlier."
    assert the_formula_still_governs(encounter) is False


def test_a_burn_past_the_window_is_passed_over_entirely() -> None:
    """Not deferred into a counter: the formula has no phase to prescribe for it."""
    encounter = a_burn()
    encounter["note"]["note"]["daily_notes"] = "Burn sustained 3 months ago, 30 % TBSA."
    assert settled({}, [encounter]) == {}
    assert the_crystalloid_orders(encounter)[0]["dosage"] == 1000.0


def test_a_mild_burn_past_the_window_is_not_the_formula_s_either() -> None:
    assert the_formula_still_governs(a_burn(severity="Mild")) is False


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_burn_the_formula_governs_dates_itself_outside_its_window(cohort: str) -> None:
    adrift = []
    for mrn, encounter in every_major_burn():
        since = the_hours_since_the_injury(encounter)
        if the_formula_still_governs(encounter) and since is not None:
            if since > THE_FORMULA_GOVERNS_THE_FIRST_HOURS:
                adrift.append(f"{mrn} E{encounter['metadata'].get('event_index')} {since}")
    assert adrift == [], adrift


def test_the_corpus_still_dates_the_burns_the_pass_reasoned_about() -> None:
    """A fourth dated burn, or a dating that drifts away, changes what was measured."""
    dated = [(mrn, the_hours_since_the_injury(one)) for mrn, one in every_major_burn()
             if the_hours_since_the_injury(one) is not None]
    assert len(dated) == A_BURN_DATED_AT_ALL
    past = [one for one in dated if one[1] > THE_FORMULA_GOVERNS_THE_FIRST_HOURS]
    assert len(past) == A_BURN_THE_FORMULA_NO_LONGER_GOVERNS


def test_the_record_whose_dating_is_corroborated_claims_no_formula() -> None:
    """EV000071 never falls hypotensive and takes a single bolus, so its dating is the true side."""
    mrn, index = AN_ORDER_NO_LONGER_CLAIMING_IT[0][:2]
    encounter = the_visit(mrn, index)
    assert the_formula_still_governs(encounter) is False
    assert THE_FORMULA_NAMED not in the_prose_of(encounter)
    assert all(THE_FORMULA_NAMED not in str(one.get("duration"))
               for one in encounter.get("medications") or ())


@pytest.mark.parametrize("row", AS_THE_BURN_IS_DATED + AS_THE_FORMULA_IS_UNCLAIMED)
def test_every_hand_row_reads_the_new_way_and_not_the_old(row: tuple) -> None:
    mrn, index, field, written, instead = row
    said = str((the_visit(mrn, index)["note"]["note"]).get(field) or "")
    assert instead in said
    assert written not in said


@pytest.mark.parametrize("row", AS_THE_BURN_IS_DATED)
def test_every_re_dated_burn_is_back_inside_the_window(row: tuple) -> None:
    """The point of moving the clause: the formula that wrote its orders now governs it again."""
    encounter = the_visit(row[0], row[1])
    assert the_formula_still_governs(encounter) is True


@pytest.mark.parametrize("row", AN_ORDER_NO_LONGER_CLAIMING_IT)
def test_every_unclaimed_order_runs_the_window_it_was_given(row: tuple) -> None:
    mrn, index, written, instead = row
    durations = [str(one.get("duration")) for one in the_visit(mrn, index).get("medications") or ()]
    assert instead in durations
    assert written not in durations


def test_a_hand_row_whose_passage_reads_neither_way_is_raised_on() -> None:
    """A row that has gone stale must not pass silently as nothing to do."""
    encounter = a_burn()
    encounter["note"]["note"]["assessment"] = "Nothing of the sort."
    with pytest.raises(ValueError):
        settled({"mrn_no": AS_THE_FORMULA_IS_UNCLAIMED[0][0]},
                [{**encounter, "metadata": {**encounter["metadata"],
                                            "event_index": AS_THE_FORMULA_IS_UNCLAIMED[0][1]}}])


def test_every_repair_name_the_report_uses_writes_the_cohort_out() -> None:
    """A repair counted under a name outside this tuple is made and thrown away."""
    assert len(AS_A_REWRITE_IS_REPORTED) == 4
    assert len(set(AS_A_REWRITE_IS_REPORTED)) == 4


def test_the_report_tells_a_repair_from_a_record_left_alone() -> None:
    """A census counter is not unfinished work, so "nothing to repair" has to read as empty."""
    report = as_the_report_reads({"a thing mended": 2,
                                  "a record already right, left alone": 7})
    assert report == {"repaired": {"a thing mended": 2},
                      "left alone": {"a record already right": 7}}


def test_a_report_with_nothing_in_it_reads_as_settled() -> None:
    assert as_the_report_reads({}) == {"repaired": {}, "left alone": {}}


def test_a_report_of_only_census_counters_still_reads_as_settled() -> None:
    """Which is the state the corpus is in: every such record is already right."""
    report = as_the_report_reads({"a record already right, left alone": 7})
    assert report["repaired"] == {}
    assert report["left alone"]
