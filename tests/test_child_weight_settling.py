"""Putting a child's weight back on the line their own record draws."""

from sampling.settle_child_weights import _between, _restate_in_note


class _Visit:
    def __init__(self, days: float, weight: float):
        self.days, self.weight_kg = days, weight


def test_the_day_between_two_measurements_falls_on_the_line():
    assert _between(_Visit(-60, 8.0), _Visit(-30, 9.0), -45) == 8.5


def test_two_measurements_on_one_day_draw_no_line():
    assert _between(_Visit(-30, 8.0), _Visit(-30, 9.0), -30) is None


def test_the_observation_line_is_restated():
    event = {"note": {"note": {"objective": "Height 99 cm, weight 11.3 kg, afebrile."}}}
    _restate_in_note(event, 11.3, 7.7)
    assert event["note"]["note"]["objective"] == "Height 99 cm, weight 7.7 kg, afebrile."


def test_a_trailing_zero_is_still_the_same_figure():
    event = {"note": {"note": {"objective": "weight 52.0 kg"}}}
    _restate_in_note(event, 52.0, 45.0)
    assert event["note"]["note"]["objective"] == "weight 45 kg"


def test_a_weight_the_sentence_is_not_about_keeps_its_number():
    event = {"note": {"note": {"objective": "weight 52.0 kg; he has lost 4 kg since March."}}}
    _restate_in_note(event, 52.0, 45.0)
    assert "lost 4 kg" in event["note"]["note"]["objective"]


def test_a_figure_that_is_not_the_weight_being_replaced_is_left_alone():
    event = {"note": {"note": {"objective": "weight 40 kg"}}}
    _restate_in_note(event, 52.0, 45.0)
    assert event["note"]["note"]["objective"] == "weight 40 kg"


def test_an_encounter_with_no_recorded_weight_is_left_alone():
    event = {"note": {"note": {"objective": "weight 40 kg"}}}
    _restate_in_note(event, None, 45.0)
    assert event["note"]["note"]["objective"] == "weight 40 kg"
