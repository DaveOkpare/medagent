"""The medication corrections in `sampling.fix_prescription_errors`."""

from collections import Counter

import pytest

from sampling.fix_prescription_errors import (CLOFAZIMINE, WITHDRAWAL_CHLORDIAZEPOXIDE_MG,
                                              WITHDRAWAL_COURSE, _complete_leprosy_regimen,
                                              _correct_withdrawal_course, _dose_by_weight)


def _order(**fields):
    order = {"drug_name": "artesunate", "dosage": 144.0, "dosage_unit": "mg", "route": "intravenous",
             "frequency": "every 12 hours", "duration": "3 days"}
    order.update(fields)
    return order


def test_artesunate_follows_the_patients_weight():
    order = _order()
    assert _dose_by_weight(order, 110.0, Counter())
    assert order["dosage"] == pytest.approx(264.0)


def test_a_dose_already_within_tolerance_is_left_alone():
    order = _order()
    assert not _dose_by_weight(order, 60.0, Counter())
    assert order["dosage"] == 144.0


def test_a_child_is_dosed_no_lower_than_the_minimum_weight():
    """A body under the dosing floor is dosed at the floor, and at the small-body rate of 3 mg/kg."""
    order = _order(dosage=1.0)
    assert _dose_by_weight(order, 2.0, Counter())
    assert order["dosage"] == pytest.approx(15.0)


def test_treatment_dose_enoxaparin_follows_the_weight():
    order = _order(drug_name="enoxaparin", dosage=1.0, frequency="every 12 hours")
    assert _dose_by_weight(order, 70.0, Counter())
    assert order["dosage"] == pytest.approx(70.0)


def test_prophylactic_enoxaparin_keeps_its_fixed_dose():
    order = _order(drug_name="enoxaparin", dosage=40.0, frequency="once daily")
    assert not _dose_by_weight(order, 95.0, Counter())
    assert order["dosage"] == 40.0


def test_a_dose_in_another_unit_is_not_read_as_milligrams():
    order = _order(dosage=2.4, dosage_unit="mL")
    assert not _dose_by_weight(order, 70.0, Counter())


def test_a_patient_with_no_recorded_weight_is_left_alone():
    order = _order()
    assert not _dose_by_weight(order, None, Counter())


def test_chlordiazepoxide_charted_indefinitely_becomes_a_taper():
    order = _order(drug_name="chlordiazepoxide", dosage=20.0, frequency="four times daily",
                   duration="indefinite")
    assert _correct_withdrawal_course(order, Counter())
    assert order["duration"] == WITHDRAWAL_COURSE


def test_a_dose_below_the_smallest_capsule_is_lifted():
    order = _order(drug_name="chlordiazepoxide", dosage=0.5, duration="5 days")
    assert _correct_withdrawal_course(order, Counter())
    assert order["dosage"] == WITHDRAWAL_CHLORDIAZEPOXIDE_MG


def test_a_withdrawal_course_already_written_as_one_is_left_alone():
    order = _order(drug_name="chlordiazepoxide", dosage=20.0, duration="reducing over 7 days")
    assert not _correct_withdrawal_course(order, Counter())


def _leprosy_event(plan: str):
    return {"metadata": {"linked_condition": "Leprosy", "diagnoses": [{"name": "Multibacillary leprosy"}]},
            "note": {"note": {"plan": plan}}}


def test_clofazimine_is_added_to_the_orders_and_to_the_note():
    event = _leprosy_event("Rifampicin 600 mg once monthly, dapsone 100 mg daily and prednisolone 40 mg.")
    orders = [_order(drug_name="rifampicin"), _order(drug_name="dapsone")]
    assert _complete_leprosy_regimen(event, orders, Counter()) == 1
    assert orders[-1]["drug_name"] == CLOFAZIMINE["drug_name"]
    assert "clofazimine 50 mg daily" in event["note"]["note"]["plan"]


def test_a_regimen_the_note_does_not_write_out_is_left_alone():
    event = _leprosy_event("Multibacillary leprosy; rifampicin prophylaxis for household contacts.")
    orders = [_order(drug_name="rifampicin")]
    assert _complete_leprosy_regimen(event, orders, Counter()) == 0
    assert len(orders) == 1


def test_a_complete_regimen_is_not_given_a_fourth_drug():
    event = _leprosy_event("Rifampicin 600 mg monthly, dapsone 100 mg daily, clofazimine 50 mg daily.")
    orders = [_order(drug_name="rifampicin"), _order(drug_name="dapsone"),
              _order(drug_name="clofazimine")]
    assert _complete_leprosy_regimen(event, orders, Counter()) == 0


def test_paucibacillary_leprosy_is_not_given_clofazimine():
    event = {"metadata": {"linked_condition": "Leprosy", "diagnoses": [{"name": "Paucibacillary leprosy"}]},
             "note": {"note": {"plan": "Rifampicin 600 mg monthly and dapsone 100 mg daily."}}}
    orders = [_order(drug_name="rifampicin"), _order(drug_name="dapsone")]
    assert _complete_leprosy_regimen(event, orders, Counter()) == 0


def test_an_insulin_rate_that_is_the_per_kilogram_figure_is_worked_out_from_the_weight():
    from collections import Counter
    from sampling.fix_prescription_errors import correct_orders
    events = [{"metadata": {"event_index": 1}, "note": {"note": {}},
               "medications": [{"drug_name": "insulin regular", "dosage": 0.1,
                                "dosage_unit": "units/hour", "route": "intravenous",
                                "frequency": "continuous infusion", "duration": "ongoing"}]}]
    assert correct_orders(events, 70.0, Counter()) >= 1
    assert events[0]["medications"][0]["dosage"] == 7.0


def test_an_insulin_rate_already_worked_out_is_left_alone():
    from collections import Counter
    from sampling.fix_prescription_errors import correct_orders
    events = [{"metadata": {"event_index": 1}, "note": {"note": {}},
               "medications": [{"drug_name": "insulin regular", "dosage": 6.0,
                                "dosage_unit": "units/hour", "route": "intravenous",
                                "frequency": "continuous infusion", "duration": "ongoing"}]}]
    correct_orders(events, 60.0, Counter())
    assert events[0]["medications"][0]["dosage"] == 6.0


def test_an_order_with_no_dose_takes_the_one_the_weight_decides():
    from collections import Counter
    from sampling.fix_prescription_errors import _dose_from_the_weight
    order = {"drug_name": "alteplase", "dosage": 0.0, "dosage_unit": "mg", "route": "intravenous",
             "frequency": "once only", "duration": "over 60 minutes"}
    assert _dose_from_the_weight(order, 95.0, Counter())
    assert order["dosage"] == 85.5


def test_a_weight_based_dose_is_capped_at_the_licensed_maximum():
    from collections import Counter
    from sampling.fix_prescription_errors import _dose_from_the_weight
    order = {"drug_name": "alteplase", "dosage": 0.0, "dosage_unit": "mg"}
    _dose_from_the_weight(order, 140.0, Counter())
    assert order["dosage"] == 90.0
