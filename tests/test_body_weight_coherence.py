"""Body size agreement between biodata, recorded EMR weights and an obesity diagnosis."""

import pytest

from sampling.body_weight_coherence import (
    OBESE_BMI_RANGE,
    body_mass_index,
    expected_weight_today,
    is_obese,
    is_overweight,
    median_size,
    obesity_without_obese_bmi,
    recorded_weights,
    reconcile_body_weight,
    size_on,
    weight_disagrees_with_record,
)

HEIGHT_CM = 170.0


def _patient(age=40.0, weight=65.0, conditions=(), sex="M"):
    return {"mrn_no": "PT1", "age": age, "sex": sex, "weight_kg": weight, "height_cm": HEIGHT_CM,
            "medical_conditions": list(conditions)}


def _event(date_offset, weight, subjective="Seen for review."):
    return {"metadata": {"date_offset": date_offset, "linked_condition": "Hypertension"},
            "vitals": {"weight_kg": weight}, "note": {"note": {"subjective": subjective}}}


def test_body_mass_index_uses_metres():
    assert body_mass_index(72.25, 170.0) == pytest.approx(25.0)


def test_median_size_interpolates_between_reference_ages():
    weight, height = median_size(0.125, "M")
    assert weight == pytest.approx((3.3 + 6.0) / 2)
    assert height == pytest.approx((50 + 61) / 2)


def test_median_size_girls_are_lighter():
    assert median_size(5.0, "F")[0] < median_size(5.0, "M")[0]


def test_median_size_past_last_reference_age_uses_last_row():
    assert median_size(30.0, "M") == median_size(16.0, "M")


def test_recorded_weights_skip_template_encounters_and_placeholders():
    template = _event("-1 month", 90.0, subjective="Ada presented with Hypertension.")
    placeholder = _event("-2 months", 80.0)
    placeholder["metadata"]["placeholder"] = True
    assert recorded_weights([template, placeholder, _event("-3 months", 70.0)]) == [(90.0, 70.0)]


def test_recorded_weights_are_sorted_most_recent_first():
    weights = recorded_weights([_event("-6 months", 70.0), _event("-2 weeks", 72.0)])
    assert [weight for _, weight in weights] == [72.0, 70.0]


def test_adult_weight_matching_latest_measurement_agrees():
    assert not weight_disagrees_with_record(_patient(weight=70.0), [_event("-1 month", 74.0)])


def test_adult_weight_far_from_latest_measurement_disagrees():
    assert weight_disagrees_with_record(_patient(weight=50.0), [_event("-1 month", 90.0)])


def test_measurement_older_than_a_year_is_not_compared():
    assert not weight_disagrees_with_record(_patient(weight=50.0), [_event("-2 years", 90.0)])


def test_child_measurement_is_grown_forward_before_comparing():
    patient = _patient(age=0.4, weight=median_size(0.4, "M")[0])
    earlier_event = _event("-60 days", median_size(0.4 - 60 / 365.25, "M")[0])
    assert expected_weight_today(patient, recorded_weights([earlier_event])) == pytest.approx(patient["weight_kg"], rel=0.02)


def test_obesity_with_obese_bmi_is_coherent():
    assert not obesity_without_obese_bmi(_patient(weight=95.0, conditions=["Obesity"]))


def test_obesity_within_one_bmi_unit_of_thirty_is_tolerated():
    weight = 29.2 * (HEIGHT_CM / 100) ** 2
    assert not obesity_without_obese_bmi(_patient(weight=weight, conditions=["Obesity"]))


def test_obesity_with_lean_bmi_is_flagged():
    assert obesity_without_obese_bmi(_patient(weight=60.0, conditions=["Obesity"]))


def test_obesity_rule_ignores_children():
    assert not obesity_without_obese_bmi(_patient(age=10.0, weight=30.0, conditions=["Obesity"]))


def test_reconcile_takes_latest_measured_weight():
    patient = _patient(weight=50.0)
    changes = reconcile_body_weight(patient, [_event("-3 weeks", 88.0), _event("-6 months", 86.0)])
    assert patient["weight_kg"] == 88.0
    assert len(changes) == 1


def test_reconcile_leaves_matching_weight_unchanged():
    patient = _patient(weight=70.0)
    assert reconcile_body_weight(patient, [_event("-3 weeks", 71.0)]) == []


def test_reconcile_drops_obesity_contradicted_by_every_measurement():
    patient = _patient(weight=60.0, conditions=["Hypertension", "Obesity"])
    reconcile_body_weight(patient, [_event("-3 weeks", 61.0), _event("-6 months", 62.0)])
    assert patient["medical_conditions"] == ["Hypertension"]


def test_reconcile_raises_unmeasured_weight_into_obese_range():
    patient = _patient(weight=60.0, conditions=["Obesity"])
    reconcile_body_weight(patient, [])
    assert OBESE_BMI_RANGE[0] <= body_mass_index(patient["weight_kg"], HEIGHT_CM) <= OBESE_BMI_RANGE[1] + 0.1


def test_reconcile_carries_obesity_weight_into_copied_emr_weights():
    patient = _patient(weight=60.0, conditions=["Obesity"])
    events = [_event("-1 month", 60.0), _event("-8 months", 60.0)]
    reconcile_body_weight(patient, events)
    assert {event["vitals"]["weight_kg"] for event in events} == {patient["weight_kg"]}


def test_reconcile_obesity_uses_measured_obese_weight_before_dropping_label():
    patient = _patient(weight=60.0, conditions=["Obesity"])
    reconcile_body_weight(patient, [_event("-2 years", 95.0), _event("-3 years", 70.0)])
    assert patient["weight_kg"] == 95.0
    assert "Obesity" in patient["medical_conditions"]


def test_is_overweight_and_is_obese_thresholds_for_adults():
    overweight = _patient(weight=26.0 * (HEIGHT_CM / 100) ** 2)
    assert is_overweight(overweight) and not is_obese(overweight)


def test_is_obese_for_child_uses_weight_for_age():
    heavy_child = _patient(age=8.0, weight=median_size(8.0, "M")[0] * 1.5)
    assert is_obese(heavy_child)


def test_size_on_adult_uses_nearest_measurement_within_a_year():
    weight, height = size_on(_patient(weight=70.0), 200.0, [(30.0, 80.0), (180.0, 76.0)])
    assert (weight, height) == (76.0, HEIGHT_CM)


def test_size_on_adult_without_nearby_measurement_uses_biodata():
    assert size_on(_patient(weight=70.0), 900.0, [(30.0, 80.0)])[0] == 70.0


def test_size_on_child_keeps_growth_centile():
    median_now = median_size(6.0, "F")[0]
    child = _patient(age=6.0, weight=median_now * 1.2, sex="F")
    weight, _ = size_on(child, 3 * 365.25, [])
    assert weight == pytest.approx(median_size(3.0, "F")[0] * 1.2, abs=0.1)
