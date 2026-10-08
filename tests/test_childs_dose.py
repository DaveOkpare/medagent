"""Bringing a child's prescription back to the dose their own weight allows."""

from sampling.hold_the_childs_dose_to_their_weight import (
    A_PAEDIATRIC_TABLET,
    as_a_ward_can_measure,
    doses_held,
    the_dose_for,
    the_tablets_at,
)


def order(drug: str, dose: float, unit: str = "mg") -> dict:
    return {"drug_name": drug, "dosage": dose, "dosage_unit": unit, "route": "oral",
            "frequency": "twice daily", "duration": "5 days"}


def visit(*orders: dict, note: str = "") -> dict:
    return {"metadata": {"date_offset": "-1 month", "diagnoses": []},
            "note": {"note": {"plan": note}}, "medications": list(orders)}


def test_a_drug_dosed_by_weight_is_recognised_by_its_stem() -> None:
    assert the_dose_for("Vancomycin").usual == 15.0
    assert the_dose_for("amoxicillin clavulanate").ceiling == 35.0
    assert the_dose_for("ceftriaxone") is not None


def test_a_drug_not_dosed_by_weight_is_not_recognised() -> None:
    assert the_dose_for("dolutegravir") is None


def test_a_dose_is_rounded_down_to_what_a_ward_can_measure() -> None:
    assert as_a_ward_can_measure(115.0) == 100.0
    assert as_a_ward_can_measure(303.0) == 300.0
    assert as_a_ward_can_measure(322.5) == 300.0
    assert as_a_ward_can_measure(27.0) == 25.0


def test_a_dose_never_rounds_down_to_nothing() -> None:
    assert as_a_ward_can_measure(0.2) == 5.0


def test_a_dose_clear_of_the_ceiling_is_recomputed() -> None:
    patient = {"age": 7.0, "weight_kg": 20.2}
    encounters = [visit(order("Vancomycin", 1200.0))]
    assert doses_held(patient, encounters)["doses recomputed"] == 1
    assert encounters[0]["medications"][0]["dosage"] == 300.0


def test_a_dose_a_little_over_the_book_is_a_ward_rounding_and_stays() -> None:
    patient = {"age": 7.0, "weight_kg": 20.2}
    encounters = [visit(order("Vancomycin", 450.0))]
    assert doses_held(patient, encounters)["doses recomputed"] == 0


def test_the_prose_that_repeats_the_dose_is_restated_whatever_space_it_used() -> None:
    patient = {"age": 12.0, "weight_kg": 43.0}
    encounters = [visit(order("Metronidazole", 800.0),
                        note="Metronidazole 800 mg orally three times daily for 5 days")]
    assert doses_held(patient, encounters)["passages restated"] == 1
    assert "300 mg" in encounters[0]["note"]["note"]["plan"]


def test_an_adult_fixed_dose_tablet_becomes_the_paediatric_one() -> None:
    patient = {"age": 6.0, "weight_kg": 21.2}
    encounters = [visit(order("tenofovir/lamivudine/dolutegravir", 300.0),
                        note="Continue tenofovir/lamivudine/dolutegravir once daily")]
    done = doses_held(patient, encounters)
    assert done["adult tablets replaced"] == 1
    assert encounters[0]["medications"][0]["drug_name"] == A_PAEDIATRIC_TABLET
    assert encounters[0]["medications"][0]["dosage_unit"] == "tablet"
    assert A_PAEDIATRIC_TABLET in encounters[0]["note"]["note"]["plan"]


def test_the_paediatric_tablet_is_dosed_by_weight_band() -> None:
    assert the_tablets_at(4.0) == 2.0
    assert the_tablets_at(8.0) == 3.0
    assert the_tablets_at(13.9) == 4.0
    assert the_tablets_at(17.6) == 5.0
    assert the_tablets_at(21.2) == 6.0
    assert the_tablets_at(29.0) == 6.0


def test_the_paediatric_tablet_is_not_replaced_by_itself() -> None:
    patient = {"age": 6.0, "weight_kg": 21.2}
    encounters = [visit(order(A_PAEDIATRIC_TABLET, 5.0, "tablet"))]
    assert doses_held(patient, encounters)["adult tablets replaced"] == 0


def test_an_adult_tablet_in_a_big_enough_child_is_left_alone() -> None:
    patient = {"age": 14.0, "weight_kg": 42.0}
    encounters = [visit(order("tenofovir/lamivudine/dolutegravir", 300.0))]
    assert doses_held(patient, encounters)["adult tablets replaced"] == 0


def test_an_adult_is_not_a_child() -> None:
    assert doses_held({"age": 34.0, "weight_kg": 60.0}, [visit(order("Vancomycin", 1200.0))]) == {}


def test_a_child_with_no_weight_on_file_is_left_alone() -> None:
    assert doses_held({"age": 7.0}, [visit(order("Vancomycin", 1200.0))]) == {}


def test_a_dose_in_another_unit_is_not_milligrams() -> None:
    patient = {"age": 7.0, "weight_kg": 20.2}
    encounters = [visit(order("Vancomycin", 1200.0, "mcg"))]
    assert doses_held(patient, encounters)["doses recomputed"] == 0
