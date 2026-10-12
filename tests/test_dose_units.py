"""Measuring each dose in the unit its drug is actually given in."""

from typing import Any, Dict

import pytest

from sampling.let_the_dose_be_in_the_unit_the_drug_is_given_in import (
    AN_INFUSION_IN_MICROGRAMS,
    A_HEPARIN_BOLUS_AT_MOST,
    AS_THE_NOTE_SHOULD_READ,
    BY_INJECTION_UNDER_THE_SKIN,
    LIPASE_UNITS_WITH_A_MEAL,
    MILLIMOLES,
    ONCE_A_DAY,
    OXYGEN_FLOWS_IN,
    THE_UNIT_ITS_FORM_IS_COUNTED_IN,
    WHAT_THESE_ORDERS_SHOULD_SAY,
    AsItShouldRead,
    as_a_flow_of_gas,
    as_its_note_reads,
    by_the_route_it_can_take,
    corrected_for,
    the_unit_it_is_given_in,
)

THIN = " "


def order(drug: str, dosage: float, unit: str, route: str = "oral",
          frequency: str = "once daily") -> Dict[str, Any]:
    return {"drug_name": drug, "dosage": dosage, "dosage_unit": unit, "route": route,
            "frequency": frequency}


def visit(event: int, *orders: Dict[str, Any], weight_kg: float = 70.0,
          plan: str = "") -> Dict[str, Any]:
    return {"metadata": {"event_index": event}, "vitals": {"weight_kg": weight_kg},
            "medications": list(orders), "note": {"note": {"plan": plan}}}


@pytest.mark.parametrize("dosage,unit,expected", [
    (2.0, "mL", 2.0), (4.0, "units", 4.0), (2.0, "g", 2.0), (40.0, "units/hour", 40.0),
    (10000.0, "mL", 10.0), (1000.0, "mL", 1.0),
])
def test_oxygen_becomes_a_flow_in_litres_a_minute(dosage: float, unit: str,
                                                  expected: float) -> None:
    assert as_a_flow_of_gas(dosage, unit) == (expected, "L/min")


def test_oxygen_already_a_flow_is_left_alone() -> None:
    assert the_unit_it_is_given_in("Oxygen", 2.0, "L/min") == (2.0, "L/min")


def test_potassium_is_an_amount_of_substance() -> None:
    assert the_unit_it_is_given_in("potassium chloride", 20.0, "units") == (20.0, "mmol")
    assert the_unit_it_is_given_in("potassium chloride", 20.0, "mEq") == (20.0, "mEq")


@pytest.mark.parametrize("drug,unit", [
    ("salbutamol inhaler", "puff"),
    ("Latanoprost 0.005% ophthalmic solution", "drop"),
    ("saline nasal spray", "spray"),
    ("Oral Rehydration Salts", "sachet"),
    ("Polyvalent Snake Antivenom", "vial"),
    ("pancreatin", "capsule"),
    ("Tenofovir-Lamivudine-Dolutegravir", "tablet"),
    ("glucose tablets", "tablet"),
])
def test_a_counted_form_is_counted_in_what_it_comes_in(drug: str, unit: str) -> None:
    assert the_unit_it_is_given_in(drug, 2.0, "units")[1] == unit


@pytest.mark.parametrize("drug,unit", [
    ("dobutamine", "mcg/kg/min"), ("nitroglycerin", "mcg/min"), ("norepinephrine", "mcg/min"),
])
def test_a_microgram_infusion_is_not_measured_in_units(drug: str, unit: str) -> None:
    assert the_unit_it_is_given_in(drug, 5.0, "units/hour") == (5.0, unit)


@pytest.mark.parametrize("drug,unit", [
    ("insulin glargine", "units"), ("Packed red blood cells", "units"), ("heparin", "units"),
    ("epoetin alfa", "units"), ("penicillin V potassium", "units"),
])
def test_what_really_is_counted_in_units_keeps_them(drug: str, unit: str) -> None:
    assert the_unit_it_is_given_in(drug, 10.0, "units") == (10.0, unit)


@pytest.mark.parametrize("dosage,unit", [
    (25.0, "mg"), (2500.0, "units"), (1.0, "g"), (1500.0, "mg"), (2.0, "units"),
])
def test_a_pancreatic_enzyme_below_its_floor_had_its_thousands_lost(dosage: float,
                                                                    unit: str) -> None:
    assert the_unit_it_is_given_in("pancrelipase", dosage, unit) == (LIPASE_UNITS_WITH_A_MEAL,
                                                                     "units")


@pytest.mark.parametrize("dosage", [25000.0, 30000.0, 10000.0])
def test_a_pancreatic_enzyme_at_a_real_dose_is_left_alone(dosage: float) -> None:
    assert the_unit_it_is_given_in("pancrelipase", dosage, "units") == (dosage, "units")


def test_a_pancreatic_enzyme_in_international_units_keeps_them() -> None:
    assert the_unit_it_is_given_in("pancrelipase", 25000.0, "IU") == (25000.0, "IU")


def test_a_basal_insulin_cannot_be_swallowed() -> None:
    assert by_the_route_it_can_take("insulin glargine", "oral", "twice daily") == (
        "subcutaneous", "once daily")


def test_a_basal_insulin_already_injected_is_left_alone() -> None:
    assert by_the_route_it_can_take("insulin glargine", "subcutaneous", "once daily") == (
        "subcutaneous", "once daily")


def test_a_rapid_insulin_by_mouth_is_not_this_passs_business() -> None:
    assert by_the_route_it_can_take("insulin lispro", "oral", "twice daily") == (
        "oral", "twice daily")


def test_a_rate_per_kilogram_is_worked_out_at_the_visits_weight() -> None:
    given = order("Regular insulin", 0.1, "units", "intravenous")
    assert as_its_note_reads(given, AsItShouldRead("Regular insulin", unit="units/hour",
                                                  frequency="continuous infusion",
                                                  per_kilogram=0.1), 88.0)
    assert (given["dosage"], given["dosage_unit"]) == (9.0, "units/hour")


def test_a_weight_based_bolus_stops_at_its_ceiling() -> None:
    given = order("unfractionated heparin", 70.0, "units", "intravenous")
    as_its_note_reads(given, AsItShouldRead("unfractionated heparin", per_kilogram=70.0,
                                            rounded_to=500.0,
                                            at_most=A_HEPARIN_BOLUS_AT_MOST), 87.3)
    assert given["dosage"] == A_HEPARIN_BOLUS_AT_MOST


def test_a_weight_based_bolus_below_its_ceiling_is_worked_out() -> None:
    given = order("unfractionated heparin", 70.0, "units", "intravenous")
    as_its_note_reads(given, AsItShouldRead("unfractionated heparin", per_kilogram=70.0,
                                            rounded_to=500.0,
                                            at_most=A_HEPARIN_BOLUS_AT_MOST), 60.0)
    assert given["dosage"] == 4000.0


def test_a_visit_with_no_weight_keeps_the_dose_it_had() -> None:
    given = order("Regular insulin", 0.1, "units", "intravenous")
    as_its_note_reads(given, AsItShouldRead("Regular insulin", per_kilogram=0.1), None)
    assert given["dosage"] == 0.1


def test_the_note_is_corrected_with_the_order_it_sits_beside() -> None:
    plan = f"IV nitroglycerin infusion 10{THIN}units/hour, titrate to effect."
    encounters = [visit(9, order("nitroglycerin", 10.0, "units/hour", "intravenous"), plan=plan)]
    orders, fields, _ = corrected_for("PT000072", encounters)
    assert (orders, fields) == (1, 1)
    assert "10 micrograms/minute" in encounters[0]["note"]["note"]["plan"]


def test_a_note_written_with_an_ordinary_space_is_corrected_too() -> None:
    encounters = [visit(9, plan="IV nitroglycerin infusion 10 units/hour, titrate.")]
    assert corrected_for("PT000072", encounters)[1] == 1


def test_every_correction_changes_the_note_it_matches() -> None:
    for wrong, right in AS_THE_NOTE_SHOULD_READ:
        assert wrong.sub(right, "x") == "x"
        assert right != wrong.pattern


def test_an_empty_record_is_no_trouble() -> None:
    assert corrected_for("PT000001", None)[:2] == (0, 0)
    assert corrected_for("PT000001", [])[:2] == (0, 0)
    assert corrected_for("PT000001", [{"metadata": {}}])[:2] == (0, 0)
    assert corrected_for("PT000001", [visit(1)])[:2] == (0, 0)


def test_every_unit_this_pass_can_produce_is_one_the_schema_allows() -> None:
    from schema.EMR import DosageUnit

    allowed = {unit.value for unit in DosageUnit}
    produced = {unit for _, unit in THE_UNIT_ITS_FORM_IS_COUNTED_IN}
    produced |= set(AN_INFUSION_IN_MICROGRAMS.values())
    produced |= {OXYGEN_FLOWS_IN, MILLIMOLES}
    produced |= {should.unit for should in WHAT_THESE_ORDERS_SHOULD_SAY.values() if should.unit}
    assert produced <= allowed, produced - allowed


def test_every_route_and_frequency_this_pass_can_produce_is_one_the_schema_allows() -> None:
    from schema.EMR import Frequency, Route

    frequencies = {item.value for item in Frequency}
    produced = {should.frequency for should in WHAT_THESE_ORDERS_SHOULD_SAY.values()
                if should.frequency} | {ONCE_A_DAY}
    assert produced <= frequencies, produced - frequencies
    assert BY_INJECTION_UNDER_THE_SKIN in {item.value for item in Route}
