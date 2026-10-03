"""Letting a weight that never changes move the way a real one does."""

from sampling.let_the_weight_move import (
    ENOUGH_VISITS_TO_TELL,
    WANDERS_BY_KG,
    moved,
    never_moves,
    stays_within_the_rate,
    works_from_the_weight,
)

PATIENT = {"mrn_no": "PT1", "age": 54, "sex": "F", "weight_kg": 70.0, "height_cm": 156.5}


def visit(index: int, offset: str, weight: float, note: str = "Reviewed.") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": "Hypertension"}]},
            "vitals": {"weight_kg": weight}, "note": {"note": {"objective": note}},
            "lab_results": []}


def a_still_record(weight: float = 70.0, note: str = "Reviewed.") -> list:
    return [visit(index, f"-{(index + 1) * 60} days", weight, note) for index in range(6)]


def weights_of(events: list) -> list:
    return [event["vitals"]["weight_kg"] for event in events]


# ---- which records never move ---------------------------------------------------------------------


def test_the_same_weight_at_every_visit_never_moves():
    assert never_moves(a_still_record())


def test_a_weight_that_already_moves_is_left_alone():
    events = a_still_record()
    events[2]["vitals"]["weight_kg"] = 72.0
    assert not never_moves(events)


def test_too_short_a_record_says_nothing_about_whether_a_weight_moves():
    events = a_still_record()[:ENOUGH_VISITS_TO_TELL - 1]
    assert not never_moves(events)


def test_a_record_with_no_weights_never_moves_nothing():
    assert not never_moves([{"metadata": {"mrn_no": "PT1", "event_index": 1,
                                          "date_offset": "-60 days"}, "vitals": {}}])


# ---- which records are left to prose --------------------------------------------------------------


def test_a_note_working_from_the_weight_is_left_alone():
    """Moving the weight would make "three kilograms above baseline" untrue."""
    assert works_from_the_weight(a_still_record(note="Weight 70 kg (3 kg above baseline)"))


def test_a_note_reporting_a_weight_loss_is_left_alone():
    assert works_from_the_weight(a_still_record(note="Reports having lost 6 kg since January."))


def test_a_note_merely_calling_the_weight_stable_is_not_arithmetic():
    """A walk of a kilogram either way is what a stable weight looks like."""
    assert not works_from_the_weight(a_still_record(note="Weight stable, appetite good."))


def test_a_note_stating_the_weight_plainly_is_not_arithmetic():
    assert not works_from_the_weight(a_still_record(note="Weight 70 kg, height 156.5 cm."))


# ---- the walk -------------------------------------------------------------------------------------


def test_every_weight_in_a_still_record_is_given_a_place_on_the_walk():
    events = a_still_record()
    moved("PT1", PATIENT, events)
    assert len(set(weights_of(events))) > 1


def test_the_walk_stays_within_a_kilogram_and_a_half_of_the_recorded_weight():
    events = a_still_record()
    moved("PT1", PATIENT, events)
    assert all(abs(weight - 70.0) <= WANDERS_BY_KG + 0.05 for weight in weights_of(events))


def test_the_walk_reads_as_a_walk_rather_than_noise():
    """Neighbouring visits stay close; a weight that jumped about would be as wrong as a still one."""
    events = a_still_record()
    moved("PT1", PATIENT, events)
    weights = weights_of(events)
    assert all(abs(later - earlier) <= 1.3 for earlier, later in zip(weights, weights[1:]))


def test_the_walk_stays_inside_what_the_rate_between_visits_allows():
    events = a_still_record()
    moved("PT1", PATIENT, events)
    assert stays_within_the_rate(events)


def test_the_same_record_walks_the_same_way_twice():
    first, second = a_still_record(), a_still_record()
    moved("PT1", PATIENT, first)
    moved("PT1", PATIENT, second)
    assert weights_of(first) == weights_of(second)


def test_two_records_do_not_walk_the_same_way():
    one, other = a_still_record(), a_still_record()
    moved("PT1", PATIENT, one)
    moved("PT2", PATIENT, other)
    assert weights_of(one) != weights_of(other)


def test_a_moved_weight_reports_the_figure_it_had_and_the_figure_it_has():
    events = a_still_record()
    changed = moved("PT1", PATIENT, events)
    event, restatements = changed[0]
    assert restatements[0].was == "70"
    assert restatements[0].unit == "kg"
    assert float(restatements[0].now) == event["vitals"]["weight_kg"]


# ---- what the note works out from it --------------------------------------------------------------


def test_a_body_mass_index_the_note_states_is_recomputed():
    events = a_still_record(note="Weight 70 kg, height 156.5 cm, BMI 28.6.")
    changed = moved("PT1", PATIENT, events)
    event, restatements = changed[0]
    weight = event["vitals"]["weight_kg"]
    wanted = round(weight / (156.5 / 100) ** 2, 1)
    assert f"BMI {wanted}" in event["note"]["note"]["objective"]
    assert any("bmi" in restated.aliases for restated in restatements)


def test_a_body_mass_index_that_still_follows_is_left_as_it_reads():
    """A walk of a hundred grams does not move a body mass index to one decimal place."""
    events = a_still_record(note="BMI 28.6.")
    for event, restatements in moved("PT1", PATIENT, events):
        stated = event["note"]["note"]["objective"]
        weight = event["vitals"]["weight_kg"]
        assert f"{weight / (156.5 / 100) ** 2:.1f}" in stated


def test_a_patient_without_a_height_has_no_body_mass_index_to_recompute():
    without = dict(PATIENT)
    del without["height_cm"]
    events = a_still_record(note="Weight 70 kg, BMI 28.6.")
    for _, restatements in moved("PT1", without, events):
        assert not any("bmi" in restated.aliases for restated in restatements)
