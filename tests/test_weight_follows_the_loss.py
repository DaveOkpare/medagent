"""Making a weight fall where the record says the patient is losing it."""

from typing import Any, Dict, List

from sampling.let_the_weight_follow_the_loss import (
    A_WASTING_ILLNESS_TAKES,
    FROZEN_ACROSS_VISITS,
    is_frozen,
    settled,
    states_the_loss,
    weighings_of,
)

PATIENT = {"mrn_no": "PT1", "age": 51, "sex": "M", "weight_kg": 101.1, "height_cm": 172.0}


def visit(offset: str, weight: float, note: str = "Routine review.",
          diagnosis: str = "HIV infection") -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "date_offset": offset, "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"subjective": note}}, "vitals": {"weight_kg": weight},
            "lab_results": []}


def frozen_run(note: str) -> List[Dict[str, Any]]:
    months = [36, 32, 28, 24, 20, 16, 12, 8, 4, 1]
    run = [visit(f"-{month} months", 101.1) for month in months]
    run[-1] = visit("-1 months", 101.1, note)
    return run


def weights(encounters: List[Dict[str, Any]]) -> List[float]:
    return [weighing.weight for weighing in weighings_of(encounters)]


def test_a_stated_loss_makes_the_weight_fall() -> None:
    encounters = frozen_run("Three-week history of marked weight loss and oral thrush.")
    assert settled(dict(PATIENT), encounters)
    got = weights(encounters)
    assert got == sorted(got, reverse=True)
    assert got[0] > got[-1]


def test_the_loss_is_no_more_than_a_wasting_illness_takes() -> None:
    encounters = frozen_run("Marked weight loss over three weeks.")
    settled(dict(PATIENT), encounters)
    got = weights(encounters)
    assert (got[0] - got[-1]) <= got[0] * A_WASTING_ILLNESS_TAKES + 0.1


def test_a_denied_loss_leaves_the_weight_alone() -> None:
    encounters = frozen_run("He denies unintentional weight loss, fever or night sweats.")
    assert settled(dict(PATIENT), encounters) == 0
    assert weights(encounters) == [101.1] * len(encounters)


def test_a_diagnosis_of_weight_loss_counts_as_stating_it() -> None:
    assert states_the_loss(visit("-1 months", 80.0, "Reviewed.",
                                 "Significant unintentional weight loss under evaluation"))


def test_muscle_wasting_is_not_weight_loss() -> None:
    """A thenar eminence wastes in carpal tunnel syndrome and the weight is beside the point."""
    assert not states_the_loss(visit("-1 months", 80.0, "Mild thenar eminence wasting noted."))


def test_a_weight_that_is_being_measured_is_not_frozen() -> None:
    encounters = [visit(f"-{month} months", weight) for month, weight
                  in zip(range(36, 0, -4), (68.0, 70.0, 73.5, 65.0, 58.0, 61.7, 68.0, 70.0, 68.0))]
    assert not is_frozen(weighings_of(encounters))


def test_a_short_run_is_not_frozen_however_flat() -> None:
    encounters = [visit(f"-{month} months", 80.0) for month in range(FROZEN_ACROSS_VISITS - 1)]
    assert not is_frozen(weighings_of(encounters))


def test_a_flat_run_long_enough_is_frozen() -> None:
    encounters = [visit(f"-{month} months", 80.0) for month in range(FROZEN_ACROSS_VISITS + 1)]
    assert is_frozen(weighings_of(encounters))


def test_a_varying_weight_is_left_alone_even_beside_a_stated_loss() -> None:
    encounters = [visit(f"-{month} months", weight, "Marked weight loss over months.")
                  for month, weight in zip(range(36, 0, -4), (68.0, 70.0, 73.5, 65.0, 58.0, 61.7, 68.0, 70.0, 68.0))]
    assert settled(dict(PATIENT), encounters) == 0


def test_the_patient_baseline_follows_the_last_weight() -> None:
    patient = dict(PATIENT)
    encounters = frozen_run("Marked weight loss over three weeks.")
    settled(patient, encounters)
    assert patient["weight_kg"] == weights(encounters)[-1]


def test_an_empty_record_moves_nothing() -> None:
    assert settled(dict(PATIENT), []) == 0


# ---- carrying the fall into what quoted it ---------------------------------------------------------

A_STATED_LOSS = "Three-week history of marked weight loss and oral thrush."


def _run_quoting(said: str) -> List[Dict[str, Any]]:
    """A frozen run whose last visit states the loss and quotes its own weight in `said`."""
    run = frozen_run(A_STATED_LOSS)
    run[-1]["note"]["note"]["objective"] = said
    run[-1]["vitals"]["height_cm"] = 172.0
    return run


def _as_the_chart_writes_it(weight: float) -> str:
    """One weight written as the chart writes it, which is to one decimal place at most."""
    return f"{weight:g}" if weight == int(weight) else f"{weight:.1f}"


def test_a_passage_quoting_the_weight_is_restated_with_it() -> None:
    """A note stating a weight the visit no longer records contradicts its own chart."""
    encounters = _run_quoting("Weight 101.1 kg, height 172.0 cm.")
    settled(dict(PATIENT), encounters)
    held = _as_the_chart_writes_it(encounters[-1]["vitals"]["weight_kg"])
    assert f"Weight {held} kg" in encounters[-1]["note"]["note"]["objective"]
    assert "101.1" not in encounters[-1]["note"]["note"]["objective"]


def test_a_passage_and_the_chart_spelling_one_weight_two_ways_still_agree() -> None:
    """A note states `101.0` where the chart records `101`, which a text match walked past.

    EV000148's eighteenth visit was left reading "Weight 55.0 kg" against a chart that had moved
    it to 52.1, because the chart writes a whole number without its decimal place.
    """
    encounters = frozen_run(A_STATED_LOSS)
    for encounter in encounters:
        encounter["vitals"]["weight_kg"] = 101.0
    encounters[-1]["note"]["note"]["objective"] = "Weight 101.0 kg on the ward scale."
    settled({**PATIENT, "weight_kg": 101.0}, encounters)
    assert "Weight 101.0 kg" not in encounters[-1]["note"]["note"]["objective"]
    held = _as_the_chart_writes_it(encounters[-1]["vitals"]["weight_kg"])
    assert f"Weight {held} kg" in encounters[-1]["note"]["note"]["objective"]


def test_the_index_the_note_works_out_falls_with_the_weight() -> None:
    """A body mass index follows from the weight and the height, so it moves with the weight."""
    encounters = _run_quoting("Weight 101.1 kg, height 172.0 cm (BMI 34.2).")
    settled(dict(PATIENT), encounters)
    held = encounters[-1]["vitals"]["weight_kg"]
    assert f"(BMI {held / 1.72 ** 2:.1f})" in encounters[-1]["note"]["note"]["objective"]


def test_an_index_named_as_a_threshold_is_left_where_it_stands() -> None:
    """"BMI below 34.2" is what the ward is aiming at, not what the scale and the tape say."""
    encounters = _run_quoting("Weight 101.1 kg. Aim for a BMI below 34.2 over the year.")
    settled(dict(PATIENT), encounters)
    assert "BMI below 34.2" in encounters[-1]["note"]["note"]["objective"]


def test_a_weight_that_is_not_todays_is_left_where_it_stands() -> None:
    """A birth weight and a target weight are not what the scale read at this visit."""
    encounters = _run_quoting("Weight 101.1 kg. Target weight 101.1 kg discussed.")
    settled(dict(PATIENT), encounters)
    assert "Target weight 101.1 kg" in encounters[-1]["note"]["note"]["objective"]
